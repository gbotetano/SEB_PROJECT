"""Copies the report outputs into the repository folder results/seb/ (configs/results_export.yaml: what is included and what is not, and why)
and writes results/seb/MD5SUMS.txt plus results/seb/FILES.csv (file, source path, md5). Read-only on the outputs; the destination is
rebuilt from scratch only if it does not exist (pass --replace to rebuild it; nothing else is ever deleted)."""
import fnmatch
import hashlib
import shutil
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2paths import OUT, REPO, V8DIR  # noqa: E402
from p2config import load_yaml  # noqa: E402

C = load_yaml(Path(REPO) / "configs" / "results_export.yaml")
D = Path(REPO) / C["dest"]
if D.exists():
    if "--replace" not in sys.argv:
        raise SystemExit(f"{D} exists; pass --replace to rebuild it")
    shutil.rmtree(D)
rows = []
for group, entries in C["groups"].items():
    for e in entries:
        root, tag = (Path(V8DIR), "${cosipy_v8}/") if e.get("root") == "cosipy_v8" else (Path(OUT), "")
        base = root / e["src"]
        for f in sorted(base.glob(e["glob"])):
            if not f.is_file() or any(fnmatch.fnmatch(f.name, x) for x in C["exclude"]):
                continue
            rel = f.relative_to(base) if e.get("keep_tree") else Path(e.get("prefix", "") + f.name)
            t = D / group / rel
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, t)
            rows.append(dict(file=str(t.relative_to(D)), source=tag + str(f.relative_to(root)), bytes=f.stat().st_size, md5=hashlib.md5(f.read_bytes()).hexdigest()))
F = pd.DataFrame(rows)
assert F.file.is_unique, F[F.file.duplicated()].file.tolist()
F.to_csv(D / "FILES.csv", index=False)
(D / "MD5SUMS.txt").write_text("".join(f"{r.md5}  {r.file}\n" for r in F.itertuples()))
print(len(F), "files,", round(F.bytes.sum() / 1e6, 1), "MB ->", D)
print(F.groupby(F.file.str.split("/").str[0]).bytes.agg(["size", "sum"]))
