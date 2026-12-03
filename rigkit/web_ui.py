r"""Local web UI for qwen-spine-rig:  python spine.py web [--port 7860] [--host 127.0.0.1] [--no-browser]

Plain standard-library http.server (no new dependencies). The real work is done by `spine.py` in a
subprocess (one job at a time); this file only uploads, polls the log, serves result files and saves the
approved animation plan. Files are served from RUNS_DIR only.
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import settings  # noqa: E402

RUNS = settings.RUNS
SPINE = [sys.executable, "-u", str(ROOT / "spine.py")]   # tests may replace this with a stub command
MAX_UPLOAD = 30 * 1024 * 1024
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")
SERVE_EXT = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".mp4": "video/mp4",
             ".html": "text/html; charset=utf-8", ".json": "application/json; charset=utf-8",
             ".txt": "text/plain; charset=utf-8"}
ANIM_ORDER = ["idle", "move", "attack", "skill", "hit", "death"]

JOB = {"id": 0, "state": "idle", "title": "", "run": "", "rc": None, "lines": [], "t0": 0.0}
JOB_LOCK = threading.Lock()


# ---------------------------------------------------------------- runs
def run_name(folder):
    return folder.name.split("_", 2)[-1]


def run_stamp(folder):
    parts = folder.name.split("_", 2)
    return parts[1] if len(parts) == 3 else ""


def list_runs():
    if not RUNS.is_dir():
        return []
    out = []
    for p in RUNS.iterdir():
        if p.is_dir() and (p / "source.png").exists() and not p.name.startswith("_"):
            out.append(p)
    out.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return out


def safe_run(rid):
    """Run folder by folder name, only directly inside RUNS_DIR."""
    if not rid or "/" in rid or "\\" in rid or rid.startswith("."):
        return None
    p = (RUNS / rid)
    return p if p.is_dir() and p.resolve().parent == RUNS.resolve() else None


def find_file(R, *names):
    for n in names:
        if (R / n).is_file():
            return n
    return None


def run_info(R):
    rig = R / "rig"
    anims = {}
    for sub, base in (("rig/", rig), ("", R)):
        for ext in ("gif", "mp4"):
            for f in sorted(base.glob(f"*.{ext}")) if base.is_dir() else []:
                if f.stem != "anims3":
                    anims.setdefault(f.stem, {})[ext] = sub + f.name
    order = [n for n in ANIM_ORDER if n in anims] + sorted(n for n in anims if n not in ANIM_ORDER)
    plan = None
    plan_file = find_file(R, "rig/anim_plan_ok.json", "rig/anim_plan.json")
    if plan_file:
        try:
            plan = json.loads((R / plan_file).read_text(encoding="utf-8"))
        except Exception:
            plan = None
    return {
        "id": R.name, "name": run_name(R), "stamp": run_stamp(R), "mtime": R.stat().st_mtime,
        "images": {k: v for k, v in {
            "source": find_file(R, "source.png"),
            "qwen_sheet": find_file(R, "qwen_sheet.jpg"),
            "parts_assembled": find_file(R, "parts_assembled.jpg"),
            "rig_bones": find_file(R, "rig/rig_bones.png"),
        }.items() if v},
        "layers": len([f for f in (R / "qwen").glob("layer_*.png") if re.fullmatch(r"layer_\d+\.png", f.name)]) if (R / "qwen").is_dir() else 0,
        "plan": plan, "plan_approved": (rig / "anim_plan_ok.json").is_file(),
        "anims": [{"name": n, **anims[n]} for n in order],
        "rig_html": find_file(R, "rig/rig.html", "rig.html"),
    }


# ---------------------------------------------------------------- jobs
def start_job(title, argv, run="", env_extra=None):
    with JOB_LOCK:
        if JOB["state"] == "running":
            return None
        JOB.update(id=JOB["id"] + 1, state="running", title=title, run=run, rc=None, lines=[], t0=time.time())
        jid = JOB["id"]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", **(env_extra or {}))

    def work():
        rc = -1
        try:
            JOB["lines"].append("$ " + " ".join(Path(a).name if os.sep in a else a for a in argv[1:]))
            p = subprocess.Popen(argv, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace")
            for ln in p.stdout:
                JOB["lines"].append(ln.rstrip("\n"))
            rc = p.wait()
        except Exception as e:  # noqa: BLE001
            JOB["lines"].append(f"[web] could not start: {e!r}")
        with JOB_LOCK:
            JOB["rc"] = rc
            JOB["state"] = "done" if rc == 0 else "failed"
            JOB["lines"].append(f"[web] finished, exit code {rc} after {round(time.time() - JOB['t0'])} s")
    threading.Thread(target=work, daemon=True).start()
    return jid


def clean_image(data, dest):
    """Re-encode the upload as a plain PNG (drops metadata, rejects non-images)."""
    from io import BytesIO
    from PIL import Image
    im = Image.open(BytesIO(data))
    im.load()
    if im.width * im.height > 36_000_000:
        raise ValueError("image too large (max 36 megapixels)")
    im.convert("RGBA").save(dest, format="PNG")


# ---------------------------------------------------------------- http
class Handler(BaseHTTPRequestHandler):
    server_version = "qwen-spine-web"

    def log_message(self, *a):
        pass

    # helpers
    def send_bytes(self, code, body, ctype, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_json(self, obj, code=200):
        self.send_bytes(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def fail(self, msg, code=400):
        self.send_json({"error": msg}, code)

    def body(self, limit=MAX_UPLOAD):
        n = int(self.headers.get("Content-Length") or 0)
        if n > limit:
            raise ValueError("too large")
        return self.rfile.read(n)

    def host_ok(self):
        """Refuse requests whose Host header is not local (blocks DNS rebinding)."""
        h = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        return self.server.any_host or h in ("127.0.0.1", "localhost", "::1")

    # GET
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self.host_ok():
            return self.fail("bad host", 403)
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path in ("/", "/index.html"):
            return self.send_bytes(200, (HERE / "web_ui.html").read_bytes(), "text/html; charset=utf-8")
        if u.path == "/favicon.ico":
            return self.send_bytes(204, b"", "image/x-icon")
        if u.path == "/api/runs":
            return self.send_json([{"id": p.name, "name": run_name(p), "stamp": run_stamp(p), "mtime": p.stat().st_mtime}
                                   for p in list_runs()])
        if u.path == "/api/run":
            R = safe_run((q.get("id") or [""])[0])
            return self.send_json(run_info(R)) if R else self.fail("no such run", 404)
        if u.path == "/api/job":
            since = int((q.get("since") or ["0"])[0])
            with JOB_LOCK:
                j = {k: JOB[k] for k in ("id", "state", "title", "run", "rc")}
                j["lines"] = JOB["lines"][since:]
                j["next"] = len(JOB["lines"])
                j["elapsed"] = round(time.time() - JOB["t0"]) if JOB["t0"] else 0
            return self.send_json(j)
        if u.path.startswith("/files/"):
            return self.serve_file(unquote(u.path[len("/files/"):]))
        self.fail("not found", 404)

    def serve_file(self, rel):
        rid, _, sub = rel.partition("/")
        R = safe_run(rid)
        if not R or not sub:
            return self.fail("not found", 404)
        try:
            f = (R / sub).resolve()
        except (OSError, ValueError):
            return self.fail("not found", 404)
        root = RUNS.resolve()
        if not f.is_file() or not f.is_relative_to(root) or f.suffix.lower() not in SERVE_EXT or ".." in Path(sub).parts:
            return self.fail("not found", 404)
        data = f.read_bytes()
        ctype = SERVE_EXT[f.suffix.lower()]
        rng = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range") or "")
        if rng and (rng.group(1) or rng.group(2)):
            size = len(data)
            a = int(rng.group(1)) if rng.group(1) else max(0, size - int(rng.group(2)))
            b = min(int(rng.group(2)), size - 1) if rng.group(1) and rng.group(2) else size - 1
            if a >= size or a > b:
                return self.send_bytes(416, b"", ctype, {"Content-Range": f"bytes */{size}"})
            return self.send_bytes(206, data[a:b + 1], ctype, {"Content-Range": f"bytes {a}-{b}/{size}", "Accept-Ranges": "bytes"})
        self.send_bytes(200, data, ctype, {"Accept-Ranges": "bytes"})

    # POST
    def do_POST(self):
        if not self.host_ok():
            return self.fail("bad host", 403)
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/api/start":
                return self.api_start(q)
            if u.path == "/api/approve":
                return self.api_approve(q)
        except ValueError as e:
            return self.fail(str(e))
        except Exception as e:  # noqa: BLE001
            return self.fail(f"{type(e).__name__}: {e}", 500)
        self.fail("not found", 404)

    def api_start(self, q):
        """Body = image bytes (new run) or empty with ?run=<folder> (resume that run from its source.png)."""
        fill = q.get("fill") or "zimage"
        if fill not in ("zimage", "gpt"):
            raise ValueError("fill must be zimage or gpt")
        qwen = q.get("qwen") or "auto"
        if qwen not in ("auto", "local", "cloud"):
            raise ValueError("qwen must be auto, local or cloud")
        layers = (q.get("layers_from") or "").strip()
        if layers and not Path(layers).is_dir():
            raise ValueError(f"layers folder not found: {layers}")
        env = {"QWEN_FILL": fill}
        data = self.body()
        if q.get("run"):
            R = safe_run(q["run"])
            if not R:
                raise ValueError("no such run")
            name, img = run_name(R), R / "source.png"
            env["QWEN_STAMP"] = run_stamp(R)
        else:
            name = q.get("name") or ""
            if not NAME_RE.match(name):
                raise ValueError("name: letters, digits, _ and - only (max 40)")
            if not data:
                raise ValueError("no image")
            up = RUNS / "_uploads"
            up.mkdir(parents=True, exist_ok=True)
            img = up / f"{name}.png"
            existing = [p for p in list_runs() if run_name(p) == name]
            if existing:   # same name again: resume that run instead of starting a second one
                env["QWEN_STAMP"] = run_stamp(existing[0])
            try:
                clean_image(data, img)
            except Exception as e:  # noqa: BLE001
                raise ValueError(f"not a readable image: {e}")
        argv = SPINE + [str(img), "--name", name, "--fill", fill, "--qwen", qwen] + (["--layers-from", layers] if layers else [])
        jid = start_job(f"Run {name}", argv, run="", env_extra=env)
        if jid is None:
            return self.fail("another job is running", 409)
        self.send_json({"job": jid, "name": name})

    def api_approve(self, q):
        """Body = JSON of the (edited) animation plan. Saved as rig/anim_plan_ok.json, then `spine.py approve`."""
        R = safe_run(q.get("run", ""))
        if not R or not (R / "rig" / "anim_plan.json").is_file():
            raise ValueError("this run has no animation plan yet")
        try:
            plan = json.loads(self.body(2_000_000).decode("utf-8"))
        except Exception:
            raise ValueError("plan is not valid JSON")
        if not isinstance(plan, dict) or not isinstance(plan.get("anims"), list) or not plan["anims"]:
            raise ValueError('plan needs an "anims" list')
        with JOB_LOCK:
            if JOB["state"] == "running":
                return self.fail("another job is running", 409)
        (R / "rig" / "anim_plan_ok.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
        jid = start_job(f"Animate {run_name(R)}", SPINE + ["approve", run_name(R)], run=R.name,
                        env_extra={"QWEN_STAMP": run_stamp(R)})
        if jid is None:
            return self.fail("another job is running", 409)
        self.send_json({"job": jid})


class Server(ThreadingHTTPServer):
    any_host = False
    daemon_threads = True


def serve(host="127.0.0.1", port=7860, browser=True):
    RUNS.mkdir(parents=True, exist_ok=True)
    srv = Server((host, port), Handler)
    srv.any_host = host not in ("127.0.0.1", "localhost", "::1")
    url = f"http://{'127.0.0.1' if host in ('127.0.0.1', 'localhost') else host}:{port}/"
    print(f"qwen-spine-rig web UI: {url}   (runs in {RUNS}; Ctrl+C to stop)", flush=True)
    if srv.any_host:
        print("WARNING: listening on a non-local address; anyone who can reach it can start jobs that cost money.", flush=True)
    if browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0
