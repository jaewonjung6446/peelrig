"""스파인 파츠 결과 폴더로 리깅·애니메이션 웹 페이지(rig.html, 파일 하나)를 만든다 (2026-11-13 사용자 "리깅, 애니메이션까지 가능한 페이지").

  python rig_page.py runs/my_run      → runs/my_run/rig.html
"""
import base64, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build(run, project=None):
    run = Path(run)
    pj = run / "rig_project.json"   # 말로 만든 뼈·애니 (spine_auto.py, 11-13)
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
        # 드리운 그림자(11-14 step_shadows)는 파츠가 아니라 받는 파츠 위에 곱하기로 그린다 (D.shadows)
        (shadows if m.get("kind") == "shadow" else parts).append({**m, "src": "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode()})
    meshes = None
    try:   # 늘어나는 메시 (11-14 밤 mesh_skin.py, 기본 켬, 끄기 SPINE_MESH=0): 파츠 메시 + 자리마다 λ·κ → 페이지가 뼈 구조로 가중치
        import mesh_skin
        if mesh_skin.enabled():
            meshes = mesh_skin.build(run, log=lambda *a: None)
            meshes = {"parts": meshes["parts"], "glue": mesh_skin.GLUE}
    except Exception as e:
        print("메시 못 만듦(딱딱한 조각으로):", repr(e))
    data = {"name": run.name, "size": [W, H], "root": plan.get("root") or [W / 2, H], "parts": parts, "shadows": shadows, "project": project, "meshes": meshes}
    html = (ROOT / "rig_template.html").read_text(encoding="utf-8")
    html = html.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False)).replace("__NAME__", run.name)
    out = run / "rig.html"
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(build(sys.argv[1]))
