"""Tests for the local web UI (rigkit/web_ui.py). No GPU, no cloud: the pipeline command is replaced by a stub.

    python tests/test_web_ui.py
"""
import http.client
import json
import sys
import tempfile
import threading
import time
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rigkit"))
import web_ui  # noqa: E402
from PIL import Image  # noqa: E402

STUB = "import sys,time; print('stub', *sys.argv[1:]); sys.stdout.flush(); time.sleep(float(__import__('os').environ.get('STUB_SLEEP','0.3'))); print('done')"
passed = failed = 0


def check(name, ok, info=""):
    global passed, failed
    passed += ok
    failed += (not ok)
    print(("PASS " if ok else "FAIL ") + name + (f"  {info}" if info and not ok else ""))


def req(method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=10)
    c.putrequest(method, path, skip_host=bool(headers and "Host" in headers))
    for k, v in (headers or {}).items():
        c.putheader(k, v)
    if body is not None:
        c.putheader("Content-Length", str(len(body)))
    c.endheaders(body)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def jget(path):
    s, d = req("GET", path)
    return s, json.loads(d)


def wait_job():
    for _ in range(100):
        s, j = jget("/api/job")
        if j["state"] != "running":
            return j
        time.sleep(0.1)
    raise SystemExit("job did not finish")


def png(color=(200, 50, 50)):
    b = BytesIO()
    Image.new("RGB", (40, 60), color).save(b, "PNG", pnginfo=None)
    return b.getvalue()


tmp = Path(tempfile.mkdtemp())
runs = tmp / "runs"
R = runs / "qwenbf_1203_demo"
(R / "rig").mkdir(parents=True)
(R / "source.png").write_bytes(png())
(R / "qwen_sheet.jpg").write_bytes(b"\xff\xd8jpg")
(R / "rig" / "rig_bones.png").write_bytes(png())
(R / "rig" / "anim_plan.json").write_text(json.dumps({"creature": "x", "anims": [{"name": "idle", "how": "sway"}]}), encoding="utf-8")
(R / "rig" / "idle.mp4").write_bytes(bytes(range(256)) * 4)
(R / "rig" / "rig.html").write_text("<html>rig</html>", encoding="utf-8")
(R / "rig" / "secret.npy").write_bytes(b"x")
(tmp / "outside.txt").write_text("outside", encoding="utf-8")
web_ui.RUNS = runs
web_ui.SPINE = [sys.executable, "-u", "-c", STUB]
srv = web_ui.Server(("127.0.0.1", 0), web_ui.Handler)
PORT = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()

s, d = req("GET", "/")
check("index page", s == 200 and b"qwen-spine-rig" in d)
s, j = jget("/api/runs")
check("run list", s == 200 and [r["name"] for r in j] == ["demo"] and j[0]["stamp"] == "1203", j)
s, j = jget("/api/run?id=qwenbf_1203_demo")
check("run info: images, plan, anims, rig.html", s == 200 and set(j["images"]) == {"source", "qwen_sheet", "rig_bones"} and j["plan"]["anims"][0]["name"] == "idle"
      and j["anims"][0]["mp4"] == "rig/idle.mp4" and j["rig_html"] == "rig/rig.html" and not j["plan_approved"], j)
s, d = req("GET", "/files/qwenbf_1203_demo/rig/rig_bones.png")
check("serve a result image", s == 200 and d[:4] == b"\x89PNG")
s, d = req("GET", "/files/qwenbf_1203_demo/rig/idle.mp4", headers={"Range": "bytes=10-19"})
check("range request", s == 206 and d == bytes(range(10, 20)), (s, d))

for label, path in [
    ("traversal ../ (raw)", "/files/qwenbf_1203_demo/../../outside.txt"),
    ("traversal ../ (encoded)", "/files/qwenbf_1203_demo/%2e%2e/%2e%2e/outside.txt"),
    ("traversal in run id", "/files/../outside.txt"),
    ("traversal run id encoded", "/files/%2e%2e%2foutside.txt"),
    ("traversal backslash", "/files/qwenbf_1203_demo/..%5c..%5coutside.txt"),
    ("absolute path", "/files/qwenbf_1203_demo//etc/passwd"),
    ("file type not served (.npy)", "/files/qwenbf_1203_demo/rig/secret.npy"),
    ("api run id ../", "/api/run?id=.."),
]:
    s, d = req("GET", path)
    check(label + " blocked", s in (400, 403, 404) and b"outside" not in d, (s, d[:60]))
s, d = req("GET", "/api/runs", headers={"Host": "evil.example.com"})
check("foreign Host header refused", s == 403)

# start with an upload
s, d = req("POST", "/api/start?name=bad%20name&fill=zimage", png())
check("bad run name rejected", s == 400)
s, d = req("POST", "/api/start?name=hero&fill=zimage", b"not an image")
check("non-image rejected", s == 400)
s, d = req("POST", "/api/start?name=hero&fill=other", png())
check("bad fill rejected", s == 400)
s, d = req("POST", "/api/start?name=hero&fill=gpt&layers_from=" + str(tmp / "nope"), png())
check("missing layers folder rejected", s == 400)
s, d = req("POST", "/api/start?name=hero&fill=gpt", png())
check("start accepted", s == 200, d)
s, d2 = req("POST", "/api/start?name=hero2&fill=zimage", png())
check("second job while running -> 409", s == 409)
j = wait_job()
joined = "\n".join(j["lines"])
check("job ran the pipeline command and finished", j["state"] == "done" and "stub" in joined and "--fill gpt" in joined and "hero.png" in joined, joined)
up = runs / "_uploads" / "hero.png"
im = Image.open(up)
check("upload re-encoded as RGBA PNG without metadata", im.mode == "RGBA" and not im.info.get("exif"))

# approve
s, d = req("POST", "/api/approve?run=qwenbf_1203_demo", b"{not json")
check("approve: invalid JSON rejected", s == 400)
s, d = req("POST", "/api/approve?run=qwenbf_1203_demo", json.dumps({"anims": []}).encode())
check("approve: empty plan rejected", s == 400)
s, d = req("POST", "/api/approve?run=..", json.dumps({"anims": [{"name": "a"}]}).encode())
check("approve: bad run rejected", s == 400)
plan = {"creature": "x", "anims": [{"name": "idle", "how": "edited"}]}
s, d = req("POST", "/api/approve?run=qwenbf_1203_demo", json.dumps(plan).encode())
check("approve accepted", s == 200, d)
j = wait_job()
ok = json.loads((R / "rig" / "anim_plan_ok.json").read_text(encoding="utf-8"))
check("approved plan saved with the edit, approve command run", ok["anims"][0]["how"] == "edited" and "approve demo" in "\n".join(j["lines"]) and j["state"] == "done")
s, j2 = jget("/api/run?id=qwenbf_1203_demo")
check("run info shows approved", j2["plan_approved"] is True)

# resume an existing run
s, d = req("POST", "/api/start?run=qwenbf_1203_demo&fill=zimage")
j = wait_job()
check("resume uses the run's own source.png and stamp", s == 200 and "source.png" in "\n".join(j["lines"]) and "--name demo" in "\n".join(j["lines"]))

srv.shutdown()
print(f"\n{passed} passed, {failed} failed")
if __name__ == "__main__":
    sys.exit(1 if failed else 0)
elif failed:   # imported by `python -m unittest discover -s tests`: fail the import instead of exiting the runner
    raise AssertionError(f"{failed} web UI checks failed")
