"""Build a single-file rig and animation page (rig.html) from a run's rig folder.

  python rig_page.py runs/my_run/rig      ->  runs/my_run/rig/rig.html
"""
import base64, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build(run, project=None):
    run = Path(run)
    pj = run / "rig_project.json"   # project made by the animation step (spine_auto.py)
    if project is None and pj.exists():
        project = json.loads(pj.read_text(encoding="utf-8"))
    meta = json.loads((run / "layout.json").read_text(encoding="utf-8"))
    plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
    W, H = plan.get("size") or [0, 0]
    if not W:
        from PIL import Image
        W, H = Image.open(run / "source.png").size
    parts, shadows = [], []
    for m in meta:
        png = run / "parts" / f"{m['name']}.png"
        if not png.exists():
            continue
        # cast-shadow drawings are not parts; they are drawn multiplied over the receiving part (D.shadows)
        (shadows if m.get("kind") == "shadow" else parts).append({**{k: v for k, v in m.items() if k not in ("ko", "notes")}, "src": "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode()})
    meshes = None
    try:   # stretchy mesh (mesh_skin.py, on by default, off with SPINE_MESH=0): part meshes + per-place weights, same structure as the rig page
        import mesh_skin
        if mesh_skin.enabled():
            meshes = mesh_skin.build(run, log=lambda *a: None)
            meshes = {"parts": meshes["parts"], "glue": mesh_skin.GLUE}
    except Exception as e:
        print("mesh not built (falling back to rigid pieces):", repr(e))
    def strip_ko(o):   # Korean labels ("ko") and build notes are not shown on the page; drop them from the embedded data
        if isinstance(o, dict):
            return {k: strip_ko(v) for k, v in o.items() if k not in ("ko", "notes")}
        if isinstance(o, list):
            return [strip_ko(v) for v in o]
        return o
    project = strip_ko(project)
    data = {"name": run.name, "size": [W, H], "root": plan.get("root") or [W / 2, H], "parts": parts, "shadows": shadows, "project": project, "meshes": meshes}
    html = (ROOT / "rig_template.html").read_text(encoding="utf-8")
    html = html.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False)).replace("__NAME__", run.name)
    out = run / "rig.html"
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(build(sys.argv[1]))
