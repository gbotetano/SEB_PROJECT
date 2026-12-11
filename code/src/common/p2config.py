"""SEB_PROJECT configuration helpers (no logic of any experiment here).
 - load_yaml(path): reads a config and expands the placeholders ${repo}, ${gia_root}, ${cosipy_v8}, ${out} from configs/paths.yaml
   (p2paths), so that machine paths live ONLY in configs/paths.yaml.
 - seeds(): configs/seeds.yaml, every seed used for the numbers of the report.
 - set_determinism(threads=1): torch.use_deterministic_algorithms(True), cudnn.deterministic = True, cudnn.benchmark = False,
   CUBLAS_WORKSPACE_CONFIG=:4096:8, torch threads = 1 (call before any CUDA work).
 - run_info(device) / write_run_info(out_dir, tag, device): host, device (CPU model or GPU model), torch / CUDA versions, threads,
   determinism flags and SLURM job id, written to <out_dir>/run_devices/<tag>.csv (one file per run: no concurrent appends)."""
import os
import platform
import socket
import time
from pathlib import Path
import yaml

from p2paths import GIA, V8DIR, OUT, REPO

_SUB = {"${repo}": REPO, "${gia_root}": GIA, "${cosipy_v8}": V8DIR, "${out}": OUT}


def _expand(x):
    if isinstance(x, str):
        for k, v in _SUB.items():
            x = x.replace(k, v)
        return x
    if isinstance(x, list):
        return [_expand(v) for v in x]
    if isinstance(x, dict):
        return {k: _expand(v) for k, v in x.items()}
    return x


def load_yaml(path):
    return _expand(yaml.safe_load(Path(path).read_text()))


def seeds():
    return load_yaml(Path(REPO) / "configs" / "seeds.yaml")


def set_determinism(threads=None, script=None):
    """Torch determinism (configs/determinism.yaml). threads: torch intra-op CPU threads; if None, the value of `script` in
    configs/determinism.yaml (default 1). The env P2_TORCH_THREADS overrides both (used only by the R3 thread check)."""
    if threads is None:
        T = load_yaml(Path(REPO) / "configs" / "determinism.yaml")["torch_threads"]
        threads = T.get(script, T["default"])
    threads = int(os.environ.get("P2_TORCH_THREADS", threads))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(threads)


def _cpu_model():
    try:
        for ln in open("/proc/cpuinfo"):
            if ln.startswith("model name"):
                return ln.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def run_info(device):
    import torch
    d = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), host=socket.gethostname(), slurm_job=os.environ.get("SLURM_JOB_ID", ""),
             device=str(device), cpu_model=_cpu_model(), gpu_model=torch.cuda.get_device_name(0) if str(device).startswith("cuda") else "",
             torch=torch.__version__, cuda=str(torch.version.cuda), threads=torch.get_num_threads(),
             deterministic=torch.are_deterministic_algorithms_enabled(), cudnn_deterministic=torch.backends.cudnn.deterministic,
             cudnn_benchmark=torch.backends.cudnn.benchmark, cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""))
    return d


def write_run_info(out_dir, tag, device):
    import pandas as pd
    p = Path(out_dir) / "run_devices" / f"{tag}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(tag=tag, **run_info(device))]).to_csv(p, index=False)


def member_filter(df, keep_none=False):
    """Optional subset for reproducibility checks (R3): env P2_MEMBERS = 'ZON:793,AG:113,...' keeps only those (code, member) rows of a
    teacher-member table; keep_none=True returns an empty table (e.g. the TropSEB teachers, not part of the check). Unset: df unchanged."""
    v = os.environ.get("P2_MEMBERS")
    if not v:
        return df
    if keep_none:
        return df.iloc[:0]
    keep = {(c, int(m)) for c, m in (x.split(":") for x in v.split(","))}
    return df[[(c, int(m)) in keep for c, m in zip(df.code, df.member)]]
