"""R3 (reproducibility check): prepares the from-scratch re-runs of 1 member per glacier (the selected members, configs/seeds.yaml +
configs/r3.yaml) with ALL seeds, for DD, Oerlemans main, LUPI L2, ML1, ML2 and ForcingNet, on the same kind of device as the original runs:
 - DD (ti_teacher.py) and the start 20261210 of Oerlemans / LUPI: 4 cores (cpu_py, OMP_NUM_THREADS=4), as jobs 1585287 / 1585383 / 1585389;
 - starts 20261211-19 of Oerlemans / LUPI and ML1 / ML2 (10 seeds): 1-core tasks on one node (cpu_tasks), as the multistart and P0b jobs;
 - ForcingNet (forcingnet_v8b.py, seeds 20261210-14 and 20261215-19): 1 GPU (H100), as jobs 1585512 / 1585517, with the threads of
   configs/determinism.yaml (4, as delivered) and, apart, with 1 thread; ML1 multi-glacier seed 20261210 (as 1585491); one P6 trial on GPU.
Submit (from the repo root): each line of tasks_cpu4.txt with slurm/cpu_cmd.sbatch (-c 4), tasks_cpu1.txt with cpu_tasks.sbatch,
tasks_gpu.txt with gpu_cmds.sbatch; then python src/r3_compare.py.
The scripts run UNCHANGED except for: output directory (configs written here with out_dir under ${out}/r3), member subset (env P2_MEMBERS),
Oerlemans restricted to the variant 'main' and LUPI to the fit 'L2' (each variant / fit is computed independently of the others).
Writes configs/r3/*.yaml and <out>/r3/tasks_cpu4.txt, tasks_cpu1.txt, tasks_gpu.txt. Nothing is submitted here."""
import sys
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2paths import OUT, REPO  # noqa: E402
from p2config import load_yaml, seeds  # noqa: E402

S = seeds()
R = load_yaml(Path(REPO) / "configs" / "r3.yaml")
MEM = ",".join(f"{c}:{m}" for c, m in R["members"].items())
CR = Path(REPO) / "configs" / "r3"
CR.mkdir(exist_ok=True)
O3 = Path(OUT) / "r3"
O3.mkdir(parents=True, exist_ok=True)
raw = lambda p: yaml.safe_load(Path(p).read_text())  # noqa: E731  (keeps the ${...} placeholders)
cpu4, cpu1, gpu = [], [], []
cpu4.append(f"P2_MEMBERS={MEM} P2_OUT_P0={O3}/p0 python -u src/ti_teacher.py")
for k, s in enumerate(S["structured_starts"]):
    src_st = Path(REPO) / "configs" / ("student_oerlemans.yaml" if k == 0 else f"multistart/student_oerlemans_s{s}.yaml")
    src_lu = Path(REPO) / "configs" / ("lupi.yaml" if k == 0 else f"multistart/lupi_s{s}.yaml")
    c = raw(src_st)
    assert int(c["seed"]) == s
    c["out_dir"] = f"${{out}}/r3/student/s{s}"
    c["variants"] = {"main": c["variants"]["main"]}
    c["description"] = f"R3 copy of {src_st.name}: variant main only, out_dir under r3"
    yaml.safe_dump(c, open(CR / f"student_oerlemans_s{s}.yaml", "w"), sort_keys=False)
    lu = raw(src_lu)
    assert int(lu["seeds"]["lhs"]) == s
    lu["out_dir"] = f"${{out}}/r3/lupi/s{s}"
    lu["fits"] = {"L2": lu["fits"]["L2"]}
    lu["description"] = f"R3 copy of {src_lu.name}: fit L2 only, out_dir under r3 (student_config unchanged: the original of this start)"
    yaml.safe_dump(lu, open(CR / f"lupi_s{s}.yaml", "w"), sort_keys=False)
    (cpu4 if k == 0 else cpu1).append(f"P2_MEMBERS={MEM} python -u src/student_oerlemans.py configs/r3/student_oerlemans_s{s}.yaml")
    (cpu4 if k == 0 else cpu1).append(f"P2_MEMBERS={MEM} python -u src/lupi.py configs/r3/lupi_s{s}.yaml")
ml = ",".join(map(str, S["ml_reported"]))
for code, m in R["members"].items():
    for net in ("ML1", "ML2"):
        cpu1.append(f"ML_STOP=train15n ML_FULL=1 ML_HIST=1 ML_SAVEPRED=1 ML_OUT={O3}/ml ML_SEEDS={ml} python -u src/ml_student_v3.py {code} {m} {net} main 300")
fn = S["forcingnet"]
for grp, d, env in ((fn[:5], "fnet4_a", ""), (fn[5:], "fnet4_b", ""),                       # threads of configs/determinism.yaml (as delivered)
                    (fn[:5], "fnet_a", "P2_TORCH_THREADS=1 "), (fn[5:], "fnet_b", "P2_TORCH_THREADS=1 ")):   # 1-thread variant (shown apart)
    for code in R["forcingnet_codes"]:
        gpu.append(f"{env}FN_OUT={O3}/{d} python -u src/forcingnet_v8b.py {code} {','.join(map(str, grp))}")
gpu.append(f"ML_OUT={O3}/ml_multi python -u src/ml_multi.py {S['ml_multi'][0]} 200")                     # as job 1585491 (max 200 epochs)
gpu.append(f"ML_DEVICE=cuda ML_STOP=train15n ML_SEEDS={S['p6']['trial']} ML_OUT={O3}/p6_ML1_t04 ML_HIDDEN=64 ML_LAYERS=1 ML_LR=0.003 "
           f"ML_DROPOUT=0.2 ML_WD=0.0001 ML_SEQ=365 python -u src/ml_student_v3.py ZON {R['members']['ZON']} ML1 main 300")  # one P6 trial on GPU
for name, L in (("tasks_cpu4.txt", cpu4), ("tasks_cpu1.txt", cpu1), ("tasks_gpu.txt", gpu)):
    (O3 / name).write_text("\n".join(L) + "\n")
    print(name, len(L))
