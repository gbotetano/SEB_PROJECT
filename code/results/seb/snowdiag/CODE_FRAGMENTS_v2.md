# Fragmentos de código EFECTIVOS (snowdiag_v2, 10-dic). Reemplaza a snowdiag_v1/CODE_FRAGMENTS.md en la parte TropSEB

CODE_FRAGMENTS.md (v1) mostraba el núcleo **anterior** `M2Point._pre` de fcf185c (m2.py l. 331–356), con el umbral que borra la nieve y la lluvia pequeñas. **Ese no es el código que corrió** en el job 1583928.
Ahí, `v2_model.make_model` reemplazó en memoria `_pre` y `_post` (ver TRAZA.md). Las partes de COSIPY de CODE_FRAGMENTS.md (v1) no cambian.
Las fuentes efectivas completas están en `effective_source/`: se obtuvieron aplicando los reemplazos de `v2_model.REPL_PRE` / `REPL_POST` a `inspect.getsource` del congelado, con la misma aserción de una sola coincidencia, sin ejecutar ningún step.

## 1. Construcción del modelo en snow_diag.py

`<m2>/tropseb/p2diag/snow_diag.py`, líneas 27–35 (md5 31714ee9e6b7cf46647a486527fa65f6)
```python
HERE = Path(__file__).resolve().parent.parent
BL = HERE.parent / "baseline_v2_577"
sys.path.insert(0, str(BL / "code"))
sys.path.insert(0, str(HERE))
import v2_model as V      # noqa: E402
from glacierkd import m2 as M        # noqa: E402
from glacierkd import m2_train as T  # noqa: E402
from glacierkd import cosipy_point as cp  # noqa: E402
from hru_run import design, P_KEYS   # noqa: E402
```

`<m2>/tropseb/p2diag/snow_diag.py`, líneas 46–72 (md5 31714ee9e6b7cf46647a486527fa65f6)
```python
VALS, DIMS = design()
mains = np.array([int(SEL.loc[c, "main"]) for c in CODES])
print("mains:", dict(zip(CODES, mains)), flush=True)
cfg, p = V.default_cfg(G), V.default_params(G)
for k, v in CFG["cfg"].items():
    cfg[k] = torch.full((G,), bool(v)) if isinstance(v, bool) else torch.full((G,), float(v))
for k, v in CFG["params"].items():
    p[k] = torch.full((G,), float(v))
for j, k in enumerate(DIMS):
    (p if k in P_KEYS else cfg)[k] = torch.tensor(VALS[mains, j])
T50m = p["T50"].numpy().copy()
model = V.make_model(cfg, first_h=CFG["first_h"])
SP, ND = CFG["spinup_days"], D.Nd
with torch.no_grad():
    old = cp.H_ICE0, cp.H_ICE_LAYERS
    cp.H_ICE0, cp.H_ICE_LAYERS = 500.0, 500
    st = M.initial_state(D.first_T2[gcol], p["alb_fresh"])
    cp.H_ICE0, cp.H_ICE_LAYERS = old
    hp = torch.full((G,), float("nan"))
    for d0 in range(0, SP, 30):
        st, _, hp, _ = T.run_days(model, p, D, st, gcol, d0, min(d0 + 30, SP), hp)
    hp = torch.full_like(hp, float("nan"))
    preds, extra = [], []
    for d0 in range(0, ND, 30):
        st, pr, hp, ex = T.run_days(model, p, D, st, gcol, d0, min(d0 + 30, ND), hp, keep=True)
        preds.append(pr)
        extra.append(ex)
```

## 2. Reemplazo F5 (y F6, return) en v2_model.py

`<m2>/baseline_v2_577/code/v2_model.py`, líneas 129–143 (md5 d4c85c79a1691f4177e523b874a0d173)
```python
REPL_PRE = [
    ("        sf = (rrr / 1000.0) * (RHO_W / rho_f) * snow_frac\n"
     "        rain = rrr - sf * (rho_f / RHO_W) * 1000.0\n"
     "        sf = torch.where(sf < MIN_SNOWFALL, torch.zeros_like(sf), sf)\n"
     "        rain = torch.where(rain < MIN_SNOWFALL * rho_f, torch.zeros_like(rain), rain)\n",
     "        snow_in = rrr * snow_frac\n"                                                       # F5: exact partition, buffer
     "        rain = rrr - snow_in\n"
     "        buf = s.v2_buf + snow_in\n"
     "        rel = buf >= MIN_SNOWFALL * rho_f\n"
     "        sf = torch.where(rel, buf, torch.zeros_like(buf)) / rho_f\n"
     "        buf_new = torch.where(rel, torch.zeros_like(buf), buf)\n"),
    ("        add_ti = fresh_ti(rho_f).unsqueeze(1)\n", "        add_ti = (rho_f / RHO_ICE).unsqueeze(1)\n"),          # F6
    ("        return stack, (sf, rain, rho_f, hours, rain_acc, snow_frac, Tw), closed\n",
     "        return stack, (sf, rain, rho_f, hours, rain_acc, snow_frac, Tw, buf_new, snow_in), closed\n"),
]
```

`<m2>/baseline_v2_577/code/v2_model.py (_patched)`, líneas 210–223 (md5 d4c85c79a1691f4177e523b874a0d173)
```python
def _patched(fn, repl, extra):
    src = inspect.getsource(fn)
    for old, new in repl:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    src = textwrap.dedent(src)
    ns = dict(M.__dict__)
    ns.update(extra)
    ns["M2State"] = V3State
    ns["remesh_closed"] = lambda *a: None             # mass grid: the COSIPY closed-form remesh is not used
    exec(src, ns)
    return ns[fn.__name__]


```

`<m2>/baseline_v2_577/code/v2_model.py (make_model)`, líneas 259–270 (md5 d4c85c79a1691f4177e523b874a0d173)
```python
def make_model(cfg, first_h=FIRST_H):
    """cfg: dict of per-column tensors (keys of DEFAULTS, plus 'scf' bool)."""
    pre = _patched(M.M2Point._pre, REPL_PRE, {})
    post = _patched(M.M2Point._post, REPL_POST, {"_alb_v3": _alb_v3})

    class V3(M.M2Point):
        _pre = pre
        _post = post

        def step(self, s, f, p, member=None):
            st = s.tuple()
            K = s.h.shape[1]
```

`<m2>/baseline_v2_577/code/v2_model.py (V3.step: buf -> estado v2_buf)`, líneas 293–296 (md5 d4c85c79a1691f4177e523b874a0d173)
```python
                age_new = s.v2_age
            dead = s.v2_dead.bool() | (column_mass(new[0], new[2], new[3]) <= 0.0)
            new = tuple(new) + (n_new, Ta_new, x_new, out["buf"], age_new, dead.to(s.v2_dead.dtype))
            out = dict(out, a_ice_v2=d["a_ice"], a_snow_v2=d["a_snow"], w_v2=d["w"], n_v2=n_new, x_v2=x_new)
```

## 3. `_pre` EFECTIVO (reconstruido; es lo que corrió)

`effective_source/M2Point_pre_effective_v2_model.py`, líneas 2–29 (md5 53bf4658524e79691a89460912ba116f)
```python
def _pre(self, st, f, p):
    s = M2State(*st)
    K, N = s.h.shape[1], s.h.shape[0]
    dev, dt = s.h.device, s.h.dtype
    rho_f = torch.maximum(109.0 + 6.0 * (f["T2"] - ZERO_T) + 26.0 * torch.sqrt(f["U"]), torch.full_like(f["T2"], 50.0))
    rrr = f["RRR"] * p["rrr_mult"]
    frac0 = 0.5 * (-torch.tanh((f["T2"] - ZERO_T) - p["center"]) + 1.0)
    Tw = wet_bulb(f["T2"], f["RH"], f["P"])
    fracA = torch.sigmoid(-((Tw - 273.15) - p["T50"]) / p["s_phase"])
    snow_frac = torch.where(p["gA"], fracA, frac0)
    if "snow_frac" in f:
        snow_frac = torch.where(p["presc_phase"], f["snow_frac"], snow_frac)
    snow_in = rrr * snow_frac
    rain = rrr - snow_in
    buf = s.v2_buf + snow_in
    rel = buf >= MIN_SNOWFALL * rho_f
    sf = torch.where(rel, buf, torch.zeros_like(buf)) / rho_f
    buf_new = torch.where(rel, torch.zeros_like(buf), buf)
    snowing = sf > 0
    hours = torch.where(snowing, torch.zeros_like(s.hours), s.hours + 1.0)
    rain_acc = torch.where(snowing, torch.zeros_like(s.rain_acc), s.rain_acc + rain)
    add_h = torch.where(snowing, sf, torch.zeros_like(sf)).unsqueeze(1)
    add_T = f["T2"].clamp_max(ZERO_T).unsqueeze(1)
    add_ti = (rho_f / RHO_ICE).unsqueeze(1)
    zero = torch.zeros(N, 1, device=dev, dtype=dt)
    stack = (torch.cat([add_h, s.h], 1), torch.cat([add_T, s.T], 1), torch.cat([add_ti, s.ti], 1), torch.cat([zero, s.tw], 1))
    closed = remesh_closed(*stack, K)
    return stack, (sf, rain, rho_f, hours, rain_acc, snow_frac, Tw, buf_new, snow_in), closed
```

## 4. Salida exportada del `_post` EFECTIVO

`effective_source/M2Point_post_effective_v2_model.py`, líneas 233–238 (md5 388aaeab764135a94729e892981a7be7)
```python
    out = dict(albedo=alb, Ts=Ts, height=h.sum(1), snowheight=(h * (rho < SNOW_ICE_THR).to(dt)).sum(1),
               alb_snow=a_s, sw_net=swn, lw_net=f["LWin"] + fl["Lo"], H=fl["H"], LE=fl["LE"], B=B_out, QR=QR, Qmelt=melt_en,
               melt=melt + sub_melt, sublim=sublim, snowfall=sf * (rho_f / RHO_W) * 1000.0, rain=rain, smb=smb, sub_melt=sub_melt,
               refreeze=refreeze, runoff=runoff, f_scf=f_m, rm_err=rm_err, buf=buf_new, snow_in=snow_in, evap=evap, cond=cond, deposition=deposition, dep_x=dep_x, pen_lost=pen_lost, ext=snow_in + rain + 1000.0 * (deposition + sublim + cond + evap), g_top=B_out, snow_frac=snow_frac, Tw=Tw, S_E=S_E)
    new = (h, T, ti, tw, a_s, Ts, hours, rain_acc, S_E, r_E, r_sub)
    return new, out
```

## 5. Constante del umbral

`<m2>/diag/code_fcf185c_ro/src/glacierkd/cosipy_point.py`, líneas 31–34 (md5 71e7325363a4fd8507caad18106af0ec)
```python
SNOW_ICE_THR = 900.0
FIRST_H, STRETCH = 0.01, 1.2
MIN_SNOWFALL = 0.001          # m
MIN_LAYER = 0.001             # m
```

## 6. Suma diaria (run_days, KEEP) y CSV

`<m2>/diag/code_fcf185c_ro/src/glacierkd/m2_train.py`, líneas 250–273 (md5 6710dd8b5846f1abbd2ac361c0a89fc0)
```python
def run_days(model, p, D, state, gcol, d0, d1, hprev, keep=False):
    """Days d0..d1-1 of the record. Returns state, pred [D, N, 4], height mean of the last day, extra daily sums."""
    preds, extra = [], []
    for d in range(d0, d1):
        al, ts, he, g_, vl, ex = [], [], [], [], [], []
        for h in range(24):
            n = 24 * d + h
            v = D.valid[n][gcol]
            new, o = model.step(state, D.forcing(n, gcol), p)
            state = M.M2State(*cp.merge_valid(new.tuple(), state.tuple(), v))
            al.append(o["albedo"]); ts.append(o["Ts"]); he.append(o["height"]); g_.append(D.F[n][gcol, 3]); vl.append(v)
            if keep:
                ex.append(torch.stack([o[k] for k in KEEP]))
        V = torch.stack(vl)
        a = daily(dict(albedo=torch.stack(al), Ts=torch.stack(ts), height=torch.stack(he)), torch.stack(g_), V)
        dh = a["height"] - hprev
        hprev = torch.where(torch.isfinite(a["height"]), a["height"], hprev)
        preds.append(torch.stack([a["albedo_noon"], a["Ts_mean"], a["Ts_night"], dh], -1))
        if keep:
            extra.append((torch.stack(ex) * V.unsqueeze(1).to(torch.float64)).sum(0))
    return state, torch.stack(preds), hprev, (torch.stack(extra) if keep else None)


KEEP = ("smb", "melt", "sublim", "snowfall", "rain", "sw_net", "lw_net", "H", "LE", "B", "QR", "Qmelt", "albedo", "Ts", "snowheight", "snow_frac")
```

`<m2>/tropseb/p2diag/snow_diag.py`, líneas 76–86 (md5 31714ee9e6b7cf46647a486527fa65f6)
```python
lab = pd.read_csv("${gia_root}/inputs_albedo_20261202/phase_labels_v8.csv")
rows, ev, sm = [], [], []
for j, c in enumerate(CODES):
    g = int(gcol[j])
    s0 = D.window["start_day"][g]
    dt = pd.DatetimeIndex([D.dates[g][s0 + d] if s0 + d < len(D.dates[g]) else pd.NaT for d in range(ND)])
    sp = D.split_np[:, g]
    Ph = F[:, g, 5].reshape(ND, 24).sum(1)                                  # forcing RRR, mm/day (before rrr_mult)
    df = pd.DataFrame(dict(date=dt, split=np.where(sp == 1, "train", np.where(sp == 2, "val", "other")), alb_obs=D.obs_np[:, g, 0], dh_obs=D.obs_np[:, g, 3],
                           alb_mod=pred[:, j, 0], snowfall_mm=ext[:, K["snowfall"], j], rain_mm=ext[:, K["rain"], j], P_forcing_mm=Ph,
                           snowheight_m=ext[:, K["snowheight"], j] / 24.0, snow_frac=ext[:, K["snow_frac"], j] / 24.0, melt=ext[:, K["melt"], j]))
```

## 7. Lectura
- `snowfall` exportado = masa **liberada** del buffer: es 0 en las horas que solo acumulan y libera todo el buffer al alcanzar 0.001·ρ_f kg m⁻².
- `rain` exportado = rrr − snow_in, **sin umbral**.
- En suma, la nieve exportada es igual a la nominal salvo el buffer pendiente (≤ 0.20 mm w.e.). La réplica F5 coincide con la exportación con diferencia 0.0 (`mass_ledger_v2_summary.csv`).
- La aparente coincidencia con los valores "pre-umbral" (NOTA_v3, distinción 3) se explica por F5. **No es una inconsistencia entre el código y la salida:** el código leído en v1 no era el que corrió.
