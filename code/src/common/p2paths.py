"""Machine-specific roots, read from configs/paths.yaml (or the file in the env variable SEB_PATHS)."""
import os
from pathlib import Path
import yaml

REPO = str(Path(__file__).resolve().parents[2])   # code/ (src/common/p2paths.py -> code)
_C = yaml.safe_load(open(os.environ.get("SEB_PATHS", os.path.join(REPO, "configs", "paths.yaml"))))
GIA = os.path.expanduser(os.path.expandvars(str(_C["gia_root"])))   # code release: ${gia_root} from the environment
V8DIR = os.path.expanduser(os.path.expandvars(str(_C["cosipy_v8"])))
OUT = GIA + "/model_v8_dev/m2/seb"
