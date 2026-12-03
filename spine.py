r"""qwen-spine-rig, short commands.

  python spine.py my_char.png            image -> parts -> bones -> animation plan (stops for your approval)
  python spine.py approve my_char        approve rig/anim_plan.json as it is, then animate and render
  python spine.py plan my_char.png       dry run: stages, layer count, fill mode (no cost)
  python spine.py web [--port 7860]      local web page: upload, watch, edit the plan, approve, view results

Options for the first form:
  --name NAME          run name (default: image file name without extension)
  --layers-from DIR    use existing Qwen layers (layer_0.png ...) and skip the Qwen step
  --qwen auto|local|cloud   where Qwen-Image-Layered runs: your GPU, RunPod, or auto (local if the GPU has
                       enough VRAM, see QWEN_LOCAL_MIN_VRAM; default)
  --fill zimage|gpt    fill hidden areas locally (default) or with the OpenAI API

To change the plan before approving, edit rig/anim_plan.json and save it as rig/anim_plan_ok.json yourself,
then run `python spine.py approve my_char` (an existing anim_plan_ok.json is kept).
Everything here calls qwen_pipeline/qwen_pipeline.py; use it directly for single stages (--from / --to).
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PIPE = ROOT / "qwen_pipeline" / "qwen_pipeline.py"
WAITING = 3   # qwen_pipeline exit code: animation plan written, waiting for approval


def pipe(*args, env=None):
    print("$ python qwen_pipeline/qwen_pipeline.py " + " ".join(args), flush=True)
    return subprocess.call([sys.executable, str(PIPE), *args], env=env)


def runs_dir():
    sys.path.insert(0, str(ROOT / "rigkit"))
    try:
        import settings
        return Path(getattr(settings, "RUNS", None) or os.environ.get("RUNS_DIR") or ROOT / "runs")
    except Exception:
        return Path(os.environ.get("RUNS_DIR") or ROOT / "runs")


def find_run(name):
    """Newest run folder for this name (folders are <prefix>_<MMDD>_<name>)."""
    stamp = os.environ.get("QWEN_STAMP")   # a web/resume job pins the run folder date
    if stamp:
        for pre in ("qwenbf", "qwenpipe"):
            p = runs_dir() / f"{pre}_{stamp}_{name}"
            if p.is_dir():
                return p
    hits = [p for p in runs_dir().glob(f"*_{name}") if p.is_dir() and p.name.split("_", 2)[-1] == name]
    if not hits:
        sys.exit(f"no run folder for '{name}' in {runs_dir()}")
    return max(hits, key=lambda p: p.stat().st_mtime)


def make(image, name, layers_from, fill, qwen=None):
    env = dict(os.environ)
    if fill:
        env["QWEN_FILL"] = fill
    if qwen:
        env["QWEN_RUNNER"] = qwen
    src = str(Path(image).resolve())
    if layers_from:   # no Qwen step
        rc = pipe("run", name, "--src", src, "--layers-from", layers_from, "--to", "anim", env=env)
    else:
        rc = (pipe("run", name, "--src", src, "--to", "count", env=env)
              or pipe("qwen-batch", name, env=env)
              or pipe("run", name, "--to", "anim", env=env))
    if rc == WAITING:
        plan = find_run(name) / "rig" / "anim_plan.json"
        print(f"\nDone up to the bones. Animation plan: {plan}\n"
              f"Check it, then:  python spine.py approve {name}")
        return 0
    return rc


def approve(name):
    rig = find_run(name) / "rig"
    plan, ok = rig / "anim_plan.json", rig / "anim_plan_ok.json"
    if not ok.exists():
        if not plan.exists():
            sys.exit(f"no animation plan yet: {plan} (run `python spine.py <image>` first)")
        shutil.copyfile(plan, ok)
        print(f"approved: {ok}")
    else:
        print(f"using your approved plan: {ok}")
    return pipe("run", name, "--from", "anim")


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd = sys.argv[1]
    if cmd == "approve":
        ap = argparse.ArgumentParser(prog="spine.py approve")
        ap.add_argument("name")
        return approve(ap.parse_args(sys.argv[2:]).name)
    if cmd == "web":
        ap = argparse.ArgumentParser(prog="spine.py web")
        ap.add_argument("--port", type=int, default=7860)
        ap.add_argument("--host", default="127.0.0.1", help="default: this computer only")
        ap.add_argument("--no-browser", action="store_true")
        a = ap.parse_args(sys.argv[2:])
        sys.path.insert(0, str(ROOT / "rigkit"))
        import web_ui
        return web_ui.serve(a.host, a.port, not a.no_browser)
    if cmd == "plan":
        ap = argparse.ArgumentParser(prog="spine.py plan")
        ap.add_argument("image_or_name")
        a = ap.parse_args(sys.argv[2:])
        return pipe("plan", Path(a.image_or_name).stem)
    ap = argparse.ArgumentParser(prog="spine.py")
    ap.add_argument("image")
    ap.add_argument("--name")
    ap.add_argument("--layers-from")
    ap.add_argument("--fill", choices=["zimage", "gpt"])
    ap.add_argument("--qwen", choices=["auto", "local", "cloud"])
    a = ap.parse_args()
    if not Path(a.image).is_file():
        sys.exit(f"image not found: {a.image}")
    return make(a.image, a.name or Path(a.image).stem, a.layers_from, a.fill, a.qwen)


if __name__ == "__main__":
    sys.exit(main())
