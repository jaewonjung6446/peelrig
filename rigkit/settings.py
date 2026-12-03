"""Shared settings for qwen-spine-rig.

Lookup order for every key: environment variable > config.toml (repo root, or the file named by QSR_CONFIG) > default.
Keys in config.toml are the same names in lower case (e.g. `img_py = "..."`). See config.example.toml.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RIGKIT = REPO / "rigkit"
PIPE = REPO / "qwen_pipeline"

_cfg = {}
_cfg_path = Path(os.environ.get("QSR_CONFIG") or (REPO / "config.toml"))
if _cfg_path.exists():
    try:
        import tomllib
        _cfg = {str(k).lower(): v for k, v in tomllib.loads(_cfg_path.read_text(encoding="utf-8")).items()}
    except Exception as e:  # noqa: BLE001
        print(f"[settings] could not read {_cfg_path}: {e!r}", file=sys.stderr)


def get(key, default=None):
    v = os.environ.get(key)
    if v not in (None, ""):
        return v
    v = _cfg.get(key.lower())
    if v not in (None, ""):
        return str(v)
    return default


def path_or_none(key, default=None):
    v = get(key, default)
    if v in (None, "", "off", "none", "0"):
        return None
    return Path(os.path.expandvars(os.path.expanduser(str(v))))


# Python that has torch / diffusers / transformers / playwright (GPU side). Default: the current interpreter.
IMG_PY = get("IMG_PY", sys.executable)
# ffmpeg executable (only needed for the animation render stage)
FFMPEG = get("FFMPEG", shutil.which("ffmpeg") or "ffmpeg")
# Where run folders go
RUNS = Path(os.path.expandvars(os.path.expanduser(get("RUNS_DIR", str(REPO / "runs")))))
# Hugging Face cache (optional). Applied to os.environ when set.
HF_HOME = get("HF_HOME")
if HF_HOME:
    os.environ["HF_HOME"] = HF_HOME
# Optional boundary model checkpoint for the `count` stage (QWEN_LAYERS_AUTO=1). Not shipped with this repo.
BOUNDARY_MODEL = path_or_none("BOUNDARY_MODEL")
# Optional Z-Image inpaint LoRA for zfill. Not shipped with this repo. Unset/off = base Z-Image Turbo.
ZFILL_LORA = path_or_none("ZFILL_LORA")
# GPU lock file shared by every GPU step (one GPU job at a time)
GPU_LOCK = Path(get("GPU_LOCK", str(Path(tempfile.gettempdir()) / "qsr_gpu.lock")))
# Local scratch folder for cloud bundles
CLOUD_WORKDIR = Path(get("CLOUD_WORKDIR", str(Path(tempfile.gettempdir()) / "qsr_cloud")))
# Claude model used through the `claude` CLI
CLAUDE_MODEL = get("QP_CLAUDE", "opus")

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\malgun.ttf",                                   # Windows (Korean labels)
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
_FONT_BOLD_CANDIDATES = [r"C:\Windows\Fonts\malgunbd.ttf"] + _FONT_CANDIDATES


def _first(paths):
    for p in paths:
        if p and Path(p).exists():
            return p
    return None


FONT = get("FONT") or _first(_FONT_CANDIDATES)
FONT_BOLD = get("FONT_BOLD") or _first(_FONT_BOLD_CANDIDATES) or FONT


def font(size, bold=False):
    """PIL font for sheet labels. Falls back to PIL's default font when no TTF is found."""
    from PIL import ImageFont
    f = FONT_BOLD if bold else FONT
    try:
        return ImageFont.truetype(f, size) if f else ImageFont.load_default(size)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()
