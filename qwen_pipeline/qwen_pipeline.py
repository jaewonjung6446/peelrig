r"""PeelRig: one character image -> Qwen-Image-Layered layers -> Spine-style parts -> bones (-> animation after approval).

Stages (results stay in <RUNS_DIR>/<run>/ and existing results are skipped, so a stopped run resumes with the same command):
  read     Claude (claude CLI): look at the image, English caption for Qwen, body notes, six animation ideas   read.json
  count    (QWEN_LAYERS_AUTO=1) boundary model decides the layer count 4..12                                bcount/
  qwen     Qwen-Image-Layered on your GPU or a rented cloud GPU (qwen-batch, QWEN_RUNNER)                                           qwen/layer_*.png, qwen_sheet.jpg
  pick     Claude picks the layers to use as parts, names them, sets z order                                pick.json
  split    Claude cuts parts that hold several body regions (head + torso + tail in one Qwen layer, legs spread over
           layers) into one part per region: island numbers / points / cut lines (or boundary pieces), seam underlap
           for the fill, joint hints for the rig (QWEN_SEMANTIC_SPLIT=0 turns it off)               split/, pick.json
  gpt      fill hidden areas: QWEN_FILL=zimage (default, local Z-Image Turbo inpaint) or QWEN_FILL=gpt (OpenAI API)
  check    metrics (missing / duplicate / mismatch / MAE) + z-order fix                                    check.json
  sheet    parts sheet + source | assembled in one image                                                   parts_assembled.jpg
  anim     human-style rig (qwen_rig.py): Claude bones, 3-bone limbs, IK, physics, mesh; then an animation PLAN gate:
           without anim_plan_ok.json only anim_plan.json is written and the run stops (exit code 3)
  render   frames -> mp4 per animation, anims3.mp4, anim_sheet.jpg, Spine 4.2 JSON
  send     optional: run SEND_HOOK with the result files (--send)

  python qwen_pipeline.py run <name> --src image.png [--layers-from dir] [--from stage] [--to stage] [--send]
  python qwen_pipeline.py qwen-batch <name>... [--dry]     Qwen layers (after read/count): local GPU, or one RunPod pod
                                                           for all images (QWEN_RUNNER=auto|local|cloud)
  python qwen_pipeline.py plan <name>...                   dry run: stages, layer count, fill mode (no cost)
  python qwen_pipeline.py all [--send] [--yes]             every job in jobs.json
  python qwen_pipeline.py estimate [images]                cost estimate

원래 흐름 메모: 큐웬으로 원화 레이어 분할 → 스파인에 쓸 레이어를 클로드가 고름 → 빈 곳 채우기 → 클로드 리깅·애니.
규칙: 조립해도 실루엣이 없게 / 같은 그림이 두 파츠에 중복 금지 / 그림을 임의로 생략하지 않기 / 파츠 시트와 조립 결과를 한 장에.
"""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PIPE = Path(__file__).resolve().parent
ROOT = PIPE.parent / "rigkit"                         # rig / animation helpers (spine_parts, spine_auto, human_rig ...)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PIPE))
import settings  # noqa: E402
import semantic_split  # noqa: E402

RUNS = settings.RUNS
CLAUDE_MODEL = settings.CLAUDE_MODEL
GPT_MODEL = "gpt-image-2.6-sunburst"                 # 투명 배경 RGBA
GPT_QUALITY = os.environ.get("QP_GPT_QUALITY", "low")
QWEN_LAYERS = 8                                        # 기본(예전 흐름). 경계 흐름에선 run 마다 n_layers(R)
QWEN_STEPS = 30
# Where Qwen-Image-Layered runs: "local" (your GPU), "cloud" (RunPod) or "auto" (local when the GPU has enough VRAM,
# otherwise cloud). QWEN_LOCAL_OFFLOAD: none / model / sequential / auto (by VRAM). QWEN_LOCAL_MIN_VRAM: GB for auto.
QWEN_RUNNER = (os.environ.get("QWEN_RUNNER") or settings.get("QWEN_RUNNER", "auto")).strip().lower()
QWEN_LOCAL_OFFLOAD = (os.environ.get("QWEN_LOCAL_OFFLOAD") or settings.get("QWEN_LOCAL_OFFLOAD", "auto")).strip().lower()
QWEN_LOCAL_MIN_VRAM = float(os.environ.get("QWEN_LOCAL_MIN_VRAM") or settings.get("QWEN_LOCAL_MIN_VRAM", "16"))
FPS = 24
FF = settings.FFMPEG
STAGES = ["read", "count", "qwen", "pick", "split", "gpt", "check", "sheet", "anim", "render", "send"]

# 11-30 사용자 "경계모델로 레이어 갯수를 선 분석 → 큐웬 분절 → zimage로 파츠 부족한 부분 → 클로드로 리깅·애니" (경계 흐름, 기본 끔)
#   QWEN_LAYERS_AUTO=1 : count 단계에서 경계 모델(boundary_count.py)이 레이어 수(4~12)를 정해 bcount/boundary_count.json → 큐웬이 그 수로
#   QWEN_FILL=zimage   : gpt 단계 대신 zfill.py(큐웬 레이어 + 원화 픽셀, 모자란 곳만 로컬 Z-Image), check 는 수치·앞뒤 순서만(GPT·클로드 검사 없음)
#   둘 중 하나라도 켜면 결과 폴더는 runs/qwenbf_<월일>_<이름> (예전 qwenpipe_ 폴더와 안 겹침). 끄면 예전 흐름 그대로.
LAYERS_AUTO = settings.get("QWEN_LAYERS_AUTO", "0") == "1"
FILL = settings.get("QWEN_FILL", "zimage").strip().lower()
BFLOW = LAYERS_AUTO or FILL == "zimage"
LAYER_RE = re.compile(r"^layer_(\d+)\.png$")


def layer_files(d):
    """큐웬 원본 레이어 layer_<번호>.png (번호 순, _up 제외). 두 자리 번호(10·11)도."""
    d = Path(d)
    fs = [p for p in d.glob("layer_*.png") if LAYER_RE.match(p.name)] if d.exists() else []
    return sorted(fs, key=lambda p: int(LAYER_RE.match(p.name).group(1)))


def n_layers(R, job=None):
    """이 run 의 큐웬 레이어 수: job 의 layers > 경계 분석(bcount) > 이미 받은 레이어 수 > 기본 8."""
    if job and job.get("layers"):
        return int(job["layers"])
    bc = jread(Path(R) / "bcount" / "boundary_count.json")
    if LAYERS_AUTO and bc and bc.get("layers"):
        return int(bc["layers"])
    have = layer_files(Path(R) / "qwen")
    return len(have) if have else QWEN_LAYERS
STAMP = os.environ.get("QWEN_STAMP") or time.strftime("%m%d")   # QWEN_STAMP: 자정 넘겨도 같은 폴더(11-30)
COST_LOG = RUNS / "cost_log.jsonl"
GPT_USD = 0.043                                       # low 1024 한 번 (11-29 실측 0.042~0.0424)


def log(*a):
    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        print(line.encode("ascii", "replace").decode(), flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    with open(RUNS / "pipeline.log", "a", encoding="utf-8") as f:
        f.write(time.strftime("%m-%d ") + line + "\n")


def run_dir(name):
    return RUNS / f"{'qwenbf' if BFLOW else 'qwenpipe'}_{STAMP}_{name}"


def jread(p, default=None):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def jwrite(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def load_rgba(p):
    return np.array(Image.open(p).convert("RGBA"))


def font(n):
    return settings.font(n)


# ───────────────────────── 클로드 ─────────────────────────
def ask_claude(prompt, cwd, tag):
    """claude -p (opus) 로 묻고 마지막 ```json 블록. 그림은 Read 도구로 직접 본다."""
    cmd = [shutil.which("claude") or "claude", "-p", "--model", CLAUDE_MODEL, "--allowedTools", "Read",
           "--output-format", "text"]
    last = ""
    for attempt in range(2):
        t0 = time.time()
        r = subprocess.run(cmd, cwd=str(cwd), input=prompt, capture_output=True, text=True, encoding="utf-8", timeout=1800)
        txt = r.stdout or ""
        (Path(cwd) / f"ask_{tag}.txt").write_text(prompt + "\n\n===== 답 (%.0f초)\n" % (time.time() - t0) + txt
                                                 + "\n[stderr]\n" + (r.stderr or ""), encoding="utf-8")
        blocks = re.findall(r"```json\s*(.*?)```", txt, re.S)
        raw = blocks[-1] if blocks else txt[txt.find("{"): txt.rfind("}") + 1]
        for cand in (raw, re.sub(r",(\s*[}\]])", r"\1", re.sub(r"^\s*//.*$", "", raw, flags=re.M))):
            try:
                return json.loads(cand)
            except Exception:
                pass
        last = (r.stderr or txt)[:300]
        log(f"  클로드 {tag} 답을 못 읽음, 다시 ({attempt + 1}) {last!r}")
    raise RuntimeError(f"클로드 {tag} 실패: {last}")


# ───────────────────────── GPT 그림 틀 ─────────────────────────
def square_geom(h, w):
    s = 1024 / max(h, w)
    nw, nh = int(round(w * s)), int(round(h * s))
    return (1024 - nw) // 2, (1024 - nh) // 2, nw, nh


def to_square_white(rgba):
    h, w = rgba.shape[:2]
    x, y, nw, nh = square_geom(h, w)
    im = Image.fromarray(rgba).resize((nw, nh), Image.Resampling.LANCZOS)
    c = Image.new("RGBA", (1024, 1024), (255, 255, 255, 255))
    c.alpha_composite(im, (x, y))
    return c.convert("RGB")


def from_gpt(path, shape):
    im = Image.open(path).convert("RGBA").resize((1024, 1024), Image.Resampling.LANCZOS)
    h, w = shape[:2]
    x, y, nw, nh = square_geom(h, w)
    return np.array(im.crop((x, y, x + nw, y + nh)).resize((w, h), Image.Resampling.LANCZOS))


def load_gpt_key():
    """Optional OpenAI image-edit fill (QWEN_FILL=gpt). Key from OPENAI_API_KEY / SPINE_OPENAI_KEY or the file in OPENAI_KEY_FILE."""
    if os.environ.get("SPINE_OPENAI_KEY"):
        return
    if os.environ.get("OPENAI_API_KEY"):
        os.environ["SPINE_OPENAI_KEY"] = os.environ["OPENAI_API_KEY"]
        return
    kf = settings.path_or_none("OPENAI_KEY_FILE")
    if kf and kf.exists():
        os.environ["SPINE_OPENAI_KEY"] = kf.read_text(encoding="utf-8").strip()
        return
    raise RuntimeError("QWEN_FILL=gpt needs an OpenAI key: set OPENAI_API_KEY (or use the default QWEN_FILL=zimage)")


def clean_part(a, min_px=None):
    """GPT 가 남긴 옅은 바탕 막(알파<40)과 떨어진 작은 티끌(잡티) 지우기. 파츠를 자르는 게 아니라 점만 지운다."""
    a = a.copy()
    a[a[..., 3] < 40, 3] = 0
    m = (a[..., 3] > 0).astype(np.uint8)
    h, w = m.shape
    min_px = min_px or max(60, int(h * w * 0.00012))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    removed = 0
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < min_px:
            a[lab == i, 3] = 0
            removed += 1
    return a, removed


# ───────────────────────── 1. read ─────────────────────────
READ_PROMPT = """너는 2D 게임 몬스터 애니메이터다. Read 도구로 이 원화를 직접 본다: {src}
{hint}
1. caption_en: 이미지 레이어 분리 모델(Qwen-Image-Layered)에 줄 영어 설명 한 문장. 무엇인지, 눈에 띄는 부위(몸통·팔다리·장식·떠 있는 물건)와 색을 적고 "game character illustration on transparent background." 로 끝낸다.
2. creature_ko: 한국어 두 문장. 어떤 몸인지, 애니에서 따로 움직일 곳이 어디인지.
3. anims: 항상 여섯 가지 고정(11-30 사용자): idle(대기)·move(이동)·attack(공격)·skill(스킬)·hit(피격)·death(사망), 이 순서·이 이름(name 은 idle, move, attack, skill, hit, death).
   - 그림에 있는 부위만으로 할 수 있는 동작이어야 한다(새 이펙트 그림을 만들지 않음, 파츠 회전·이동·크기·투명도만).
   - 걷는 다리가 없으면 move 는 이 몸에 맞는 이동(기어가기·떠다니기·튀기)으로, skill 은 이 몬스터다운 특수 동작으로 정한다.
   - 위 '이전 추천'이 있으면 그 뜻을 살리되 여섯 가지를 모두 넣는다.
   name 은 위 여섯 이름 그대로, ko 는 한국어 짧은 이름, kind 는 idle|move|attack|skill|hit|death, how 는 어느 부위가 어떻게 움직이는지 한국어 한 줄.

답은 설명 없이 JSON 하나만.
```json
{{"caption_en": "...", "creature_ko": "...", "anims": [{{"name": "idle", "ko": "대기", "kind": "idle", "how": "..."}}]}}
```"""


def st_read(R, job):
    out = R / "read.json"
    if out.exists():
        return jread(out)
    hint = f"이전 추천(jobs.json hint): {job['hint']}" if job.get("hint") else ""
    rec = ask_claude(READ_PROMPT.format(src=(R / "source.png").resolve(), hint=hint), R, "read")
    assert rec.get("caption_en") and len(rec.get("anims") or []) >= 6, rec
    jwrite(out, rec)
    return rec


# ───────────────────────── 1b. count (경계 흐름) ─────────────────────────
def st_count(R, job=None):
    """경계 모델로 레이어 수 정하기 (QWEN_LAYERS_AUTO=1 일 때만). settings.IMG_PY 파이썬으로 boundary_count.py → bcount/."""
    if not LAYERS_AUTO:
        return None
    out = R / "bcount"
    if (out / "boundary_count.json").exists():
        return jread(out / "boundary_count.json")
    r = subprocess.run([IMG_PY, str(PIPE / "boundary_count.py"), str(R / "source.png"), "--out", str(out)],
                       cwd=str(PIPE), capture_output=True, text=True, encoding="utf-8", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    (R / "count_log.txt").write_text((r.stdout or "") + "\n[stderr]\n" + (r.stderr or ""), encoding="utf-8")
    if r.returncode or not (out / "boundary_count.json").exists():
        raise RuntimeError(f"레이어 수 세기 실패: {(r.stderr or '')[-500:]}")
    ev = jread(out / "boundary_count.json")
    log(f"  경계 모델 레이어 수 {ev['layers']} (큰 덩어리 {ev['big_chunks']} + 작은 {ev['mid_chunks']}/2 + 여분 {ev['spare']}, "
        f"k*={ev['k_star']}) 근거 {out / 'boundary_count.json'}")
    return ev


# ───────────────────────── 2. qwen ─────────────────────────
def qwen_finish(R):
    """큐웬 원본(작은 해상도)을 원화 크기로 키우고 레이어 시트를 만든다."""
    src = Image.open(R / "source.png").convert("RGBA")
    q = R / "qwen"
    files = layer_files(q)
    need = n_layers(R)
    if len(files) < need:
        raise RuntimeError(f"큐웬 레이어가 {len(files)}장뿐 ({need}장 필요)")
    L = []
    for p in files:
        im = Image.open(p).convert("RGBA").resize(src.size, Image.Resampling.LANCZOS)
        im.save(q / f"{p.stem}_up.png")
        L.append(im)
    cw = 360
    ch = int(cw * src.size[1] / src.size[0])
    cols = 3
    rows = math.ceil((len(L) + 1) / cols)
    sh = Image.new("RGB", (cols * (cw + 12) + 12, rows * (ch + 44) + 12), (24, 26, 30))
    d = ImageDraw.Draw(sh)
    for k, (nm, im) in enumerate([("원화", src)] + [(f"레이어 {i}", im) for i, im in enumerate(L)]):
        bg = Image.new("RGBA", im.size, (188, 188, 188, 255))
        bg.alpha_composite(im)
        c, r = k % cols, k // cols
        x, y = 12 + c * (cw + 12), 12 + r * (ch + 44)
        sh.paste(bg.convert("RGB").resize((cw, ch)), (x, y + 36))
        d.text((x, y), nm, fill=(240, 240, 240), font=font(26))
    sh.save(R / "qwen_sheet.jpg", quality=88)


def st_qwen(R, job, layers_from=None):
    q = R / "qwen"
    q.mkdir(exist_ok=True)
    if layers_from:
        for p in layer_files(layers_from):
            shutil.copy2(p, q / p.name)
        (q / "from.txt").write_text(str(layers_from), encoding="utf-8")
    need = n_layers(R, job)
    if len(layer_files(q)) < need:
        raise RuntimeError(f"Qwen layers {len(layer_files(q))}/{need}: run `qwen-batch` first (local GPU or cloud)")
    if not (R / "qwen_sheet.jpg").exists():
        qwen_finish(R)


def gpu_vram_gb():
    """Total VRAM of GPU 0 in GB from the image Python (torch), or 0 when there is no CUDA GPU."""
    try:
        r = subprocess.run([IMG_PY, "-c", "import torch;print(torch.cuda.get_device_properties(0).total_memory/2**30 "
                            "if torch.cuda.is_available() else 0)"], capture_output=True, text=True, timeout=120)
        return float((r.stdout or "0").strip().splitlines()[-1])
    except Exception:
        return 0.0


def pick_runner(vram=None):
    """(runner, offload, why). runner: local / cloud."""
    want = QWEN_RUNNER if QWEN_RUNNER in ("local", "cloud", "auto") else "auto"
    if want == "cloud":
        return "cloud", None, "QWEN_RUNNER=cloud"
    vram = gpu_vram_gb() if vram is None else vram
    off = QWEN_LOCAL_OFFLOAD
    if off not in ("none", "model", "sequential"):
        off = "none" if vram >= 22 else "model" if vram >= 14 else "sequential"
    if want == "local":
        return "local", off, f"QWEN_RUNNER=local, GPU {vram:.0f} GB"
    if vram >= QWEN_LOCAL_MIN_VRAM:
        return "local", off, f"GPU {vram:.0f} GB >= {QWEN_LOCAL_MIN_VRAM:.0f} GB"
    has_key = bool(os.environ.get("RUNPOD_API_KEY")) or Path(os.path.expanduser(
        os.environ.get("RUNPOD_KEY_FILE", "~/.runpod_key"))).exists()
    if has_key:
        return "cloud", None, f"GPU {vram:.0f} GB < {QWEN_LOCAL_MIN_VRAM:.0f} GB, RunPod key found"
    return "local", off, (f"GPU {vram:.0f} GB < {QWEN_LOCAL_MIN_VRAM:.0f} GB and no RunPod key: trying locally with "
                          f"offload={off} (slow). Set RUNPOD_API_KEY to use a cloud GPU instead")


def qwen_batch(names, dry_run=False):
    """Qwen layers for these runs, on the local GPU or on RunPod (see pick_runner)."""
    runner, off, why = pick_runner()
    log(f"qwen runner: {runner}" + (f" (offload={off})" if off else "") + f" — {why}")
    if runner == "cloud":
        return cloud_batch(names, dry_run=dry_run)
    return local_batch(names, offload=off, dry_run=dry_run)


def local_batch(names, offload="none", dry_run=False):
    """Run qwen_cloud_run.py on this PC's GPU, one image after another (GPU lock held). Same output as the cloud path."""
    jobs = load_jobs()
    NL = {n: n_layers(run_dir(n), jobs.get(n)) for n in names}
    todo = [n for n in names if len(layer_files(run_dir(n) / "qwen")) < NL[n]]
    if not todo:
        log("qwen: all layers already there")
        return {}
    for n in todo:
        if not (run_dir(n) / "read.json").exists():
            raise RuntimeError(f"{n}: run the read stage first")
        if LAYERS_AUTO and not (run_dir(n) / "bcount" / "boundary_count.json").exists():
            raise RuntimeError(f"{n}: run the count stage first (QWEN_LAYERS_AUTO=1)")
    if dry_run:
        return {"dry_run": True, "runner": "local", "offload": offload, "layers": {n: NL[n] for n in todo}}
    from gpulock import GpuLock
    res = {}
    for n in todo:
        R = run_dir(n)
        out = R / "qwen"
        out.mkdir(exist_ok=True)
        cmd = [IMG_PY, "-u", str(PIPE / "qwen_cloud_run.py"), str(R / "source.png"), str(out), "--layers", str(NL[n]),
               "--steps", str(QWEN_STEPS), "--offload", offload, "--prompt", jread(R / "read.json")["caption_en"]]
        t0 = time.time()
        log(f"  [{n}] local Qwen-Image-Layered, {NL[n]} layers, offload={offload} (first run downloads ~25 GB of weights)")
        with GpuLock(f"qwen {n}", on_wait=lambda who: log(f"  waiting for the GPU ({who})")):
            with open(R / "qwen_local.log", "w", encoding="utf-8") as lf:
                rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONIOENCODING="utf-8",
                                    GPU_LOCK_HELD="1")).returncode
        mins = round((time.time() - t0) / 60, 1)
        got = len(layer_files(out))
        res[n] = {"rc": rc, "layers": got, "minutes": mins}
        log(f"  [{n}] local qwen exit {rc}, {got}/{NL[n]} layers, {mins} min (log: {R / 'qwen_local.log'})")
        if rc or got < NL[n]:
            raise RuntimeError(f"{n}: local Qwen failed (exit {rc}), see {R / 'qwen_local.log'}. "
                               "Not enough VRAM? Try QWEN_LOCAL_OFFLOAD=sequential or QWEN_RUNNER=cloud")
    return res


def cloud_batch(names, gpu="4090", secure=True, hours=2.0, timeout_min=100, dry_run=False):
    """여러 장을 한 포드에 올려 큐웬 8레이어를 차례로 돌린다(모델 받기·pip 은 한 번). 끝나면 꼭 포드 지움."""
    gpu = os.environ.get("QWEN_CLOUD_GPU", gpu)   # 11-30: 4090 이 비었을 때 다른 GPU 로 (쉼표로 여러 개)
    secure = os.environ.get("QWEN_CLOUD_SECURE", "1" if secure else "0") == "1"
    jobs = load_jobs()
    NL = {n: n_layers(run_dir(n), jobs.get(n)) for n in names}
    todo = [n for n in names if len(layer_files(run_dir(n) / "qwen")) < NL[n]]
    if not todo:
        log("큐웬: 모두 이미 있음")
        return {}
    for n in todo:
        if not (run_dir(n) / "read.json").exists():
            raise RuntimeError(f"{n}: read 먼저")
        if LAYERS_AUTO and not (run_dir(n) / "bcount" / "boundary_count.json").exists():
            raise RuntimeError(f"{n}: count(경계 모델 레이어 수) 먼저")
    log("큐웬 레이어 수: " + ", ".join(f"{n}={NL[n]}" for n in todo))
    if dry_run:
        return {"dry_run": True, "layers": {n: NL[n] for n in todo}}
    bundle = settings.CLOUD_WORKDIR / time.strftime("%m%d_%H%M")
    bundle.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PIPE / "qwen_cloud_run.py", bundle / "run_cloud.py")
    lines = ["cd /workspace/qp",
             "export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=/workspace/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
             'pip install -q "git+https://github.com/huggingface/diffusers@396d7a4696bff6b0bc2baa7d9e41965b8383f017" '
             '"transformers==5.22.2" "bitsandbytes>=0.50" accelerate hf_transfer > pip.log 2>&1',
             "echo PIPDONE >> progress.txt"]
    for n in todo:
        R = run_dir(n)
        shutil.copy2(R / "source.png", bundle / f"src_{n}.png")
        (bundle / f"prompt_{n}.txt").write_text(jread(R / "read.json")["caption_en"], encoding="utf-8")
        lines.append(f'python -u run_cloud.py src_{n}.png out/{n} --layers {NL[n]} --steps {QWEN_STEPS} '
                     f'--prompt "$(cat prompt_{n}.txt)" > log_{n}.log 2>&1; echo "{n} $? $(date +%s)" >> progress.txt')
    lines.append("echo ALLDONE >> progress.txt")
    (bundle / "go.sh").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    cg = PIPE / "cloud_gpu.py"
    py = sys.executable
    env = dict(os.environ, PYTHONIOENCODING="utf-8", MSYS_NO_PATHCONV="1")

    def cgrun(*a, check=True):
        r = subprocess.run([py, str(cg), *a], capture_output=True, text=True, encoding="utf-8", env=env)
        log("  cloud", a[0], (r.stdout or "").strip()[-300:], (r.stderr or "").strip()[-200:])
        if check and r.returncode:
            raise RuntimeError(f"cloud_gpu {a[0]} 실패")
        return r.stdout or ""

    sys.path.insert(0, str(cg.parent))
    import cloud_gpu
    bal, _ = cloud_gpu.balance()
    # 4090 보안 시간당 $0.89, 여유 30%. 장당 4분은 8레이어 실측 → 레이어 수에 비례한다고 봄(추정, 12레이어 실측 없음)
    need = (8 + sum(4 * NL[n] / 8 for n in todo)) / 60 * 0.89 * 1.3
    if bal is not None and bal < need:
        raise RuntimeError(f"RunPod 잔액 ${bal:.2f} 가 {len(todo)}장 큐웬 예상 ${need:.2f}(여유 포함)보다 적음 → 충전 뒤 다시")
    t0 = time.time()
    cost_hr = None
    try:
        up = ["up", "--gpu", gpu, "--hours", str(hours)] + (["--secure"] if secure else [])
        cgrun(*up)
        st = cloud_gpu.state()
        cost_hr = st.get("cost_hr")
        cgrun("push", str(bundle), "/workspace/qp")
        cgrun("run", "cd /workspace/qp && (nohup bash go.sh > go.log 2>&1 &) ; sleep 1; echo started")
        done = set()
        while time.time() - t0 < timeout_min * 60:
            time.sleep(60)
            r = subprocess.run(cloud_gpu.ssh_base(st) + ["cat /workspace/qp/progress.txt 2>/dev/null; tail -c 300 /workspace/qp/log_*.log 2>/dev/null | tail -2"],
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            prog = r.stdout or ""
            done = {ln.split()[0] for ln in prog.splitlines() if ln.split() and ln.split()[0] in todo}
            log(f"  큐웬 진행 {len(done)}/{len(todo)} ({(time.time() - t0) / 60:.0f}분) {prog.strip().splitlines()[-1:] }")
            if "ALLDONE" in prog:
                break
        got = bundle / "pulled"
        cgrun("pull", "/workspace/qp/out", str(got), check=False)
        subprocess.run(cloud_gpu.ssh_base(st) + ["cat /workspace/qp/progress.txt; tail -n 5 /workspace/qp/log_*.log"],
                       stdout=open(bundle / "remote_logs.txt", "w", encoding="utf-8"), stderr=subprocess.STDOUT)
        for n in todo:
            srcd = got / "out" / n
            if len(layer_files(srcd)) >= NL[n]:
                q = run_dir(n) / "qwen"
                q.mkdir(exist_ok=True)
                for p in srcd.glob("layer_*.png"):
                    shutil.copy2(p, q / p.name)
            else:
                log(f"  {n}: 큐웬 결과 없음")
    finally:
        try:
            cgrun("down", check=False)
        except Exception as e:
            log("  down 실패", e)
        mins = (time.time() - t0) / 60
        usd = round(mins / 60 * float(cost_hr or 0.89), 3)
        rec = {"time": time.strftime("%Y-%m-%d %H:%M"), "kind": "cloud_qwen", "names": todo, "minutes": round(mins, 1),
               "cost_hr": cost_hr, "usd": usd}
        COST_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(COST_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        for n in todo:
            jwrite(run_dir(n) / "cloud_cost.json", dict(rec, usd_share=round(usd / len(todo), 3)))
        log(f"큐웬 클라우드 {mins:.0f}분 ${usd}")
    return rec


# ───────────────────────── 3. pick ─────────────────────────
PICK_PROMPT = """너는 스파인 2D 리거다. 큐웬(Qwen-Image-Layered)이 원화를 레이어 {n}장으로 나눴다. 스파인 애니에 쓸 파츠를 정하고, 파츠마다 GPT 이미지 편집에 줄 지시를 쓴다.
Read 도구로 직접 본다:
- 원화: {src}
- 레이어 시트(원화 + 레이어 번호): {sheet}
- 각 레이어 원본(원화와 같은 틀): {layers}
레이어 수치(불투명 픽셀 수, 원화 불투명 중 덮는 비율, 경계 상자): {stats}
이 그림: {creature}
추천 애니: {anims}

규칙 (사용자 11-29, 꼭 지킨다):
1. 실루엣·외곽선만 있는 선 레이어·그림자·흐린 막·바탕 덩어리 레이어는 쓰지 않는다(skip). 조립했을 때 실루엣이 보이면 안 된다.
2. 같은 그림(같은 부위)이 두 파츠에 들어가면 안 된다. 원화의 눈에 보이는 모든 부위는 정확히 한 파츠에만 그린다.
   한 레이어에 따로 움직일 것이 섞여 있으면 같은 레이어를 두 파츠의 입력으로 쓰고 각 파츠 지시에 '이것만 그리고 저것은 그리지 마라'를 분명히 적는다.
   몸통 레이어에 얼굴 구멍처럼 다른 파츠가 따로 맡는 그림이 있으면, 몸통 지시에 '그 자리를 주변 재질로 덮어 칠해 구멍 없이'라고 적는다.
3. 원화의 어떤 부위도 임의로 빠뜨리지 않는다. 레이어에 없는 부위(큐웬이 놓친 것)는 layers 를 [] 로 두면 GPT 가 원화에서 그 부위만 그린다.
4. 파츠는 애니에 따로 움직일 단위로 4~10개. 따로 안 움직일 작은 장식은 붙은 파츠에 넣는다. 깜빡일 눈은 구멍과 눈을 따로.
5. 다른 파츠 뒤에 가려졌던 곳(겹친 곳)은 그 파츠 지시의 complete 에 적어 채우게 한다. 애니로 움직이면 드러난다.
6. z 는 뒤(0)에서 앞으로. 조립했을 때 원화와 같은 앞뒤가 되게. 원화에서 몸통 앞(위)에 보이는 것(윗면에 선 작은 장식, 몸통 옆면에 붙은 것)은 몸통보다 큰 z.
   몸통보다 작은 z 인 파츠는 몸통에 가려진다는 뜻이니, 원화에서 실제로 몸통 뒤에 있는 것만.
7. 작은 부위(작은 장식 하나, 방울 하나)도 빠뜨리지 말고 어느 파츠의 keep 에 이름과 원화 속 자리(왼쪽 위 등)를 적는다.

각 파츠: name(영어 snake_case), ko(한국어), layers(입력 레이어 번호 목록, 여럿이면 합쳐서 한 장으로 준다), z,
keep(영어: 이 파츠가 담는 것 전부, 빠짐없이), complete(영어: 채울 가려진 곳), erase(영어: 입력에 섞인 다른 파츠 그림·잡티·외곽 잔선·실루엣 중 지울 것),
not_draw(영어: 그리면 안 되는 다른 파츠들 이름 나열),
rigid(true/false: 무기·도구·지팡이·방패·책·등불처럼 들거나 지닌 따로 된 딱딱한 물건이면 true. 몸의 일부(머리·얼굴·눈·몸통·팔다리)는 금속·로봇이어도 false, 머리카락·천·망토·꼬리·가방도 false).
{extra}
답은 설명 없이 JSON 하나만.
```json
{{"skip": [{{"layer": 0, "why": "한국어"}}], "parts": [{{"name": "body", "ko": "몸통", "layers": [2], "z": 0, "keep": "...", "complete": "...", "erase": "...", "not_draw": "...", "rigid": false}}], {extra_json}"notes": "한국어 한 줄"}}
```"""

# 12-03 사용자 "경우에 따라 추가 파츠 생성도 가능하게": 원화에 아예 안 보이는 부위(몸 뒤 반대쪽 팔·다리, 뒤로 돌린 손, 벌린 입, 망토 안감)
# 를 클로드가 필요할 때만 선언 → fill 단계가 로컬 Z-Image 로 새로 그림(zfill.build_extras). 끄기 QWEN_EXTRA_PARTS=0.
PICK_EXTRA = """
[추가 파츠 — 원화에 없는 파츠, 필요할 때만]
추천 애니에 꼭 필요한데 원화에 아예 안 보이는 부위가 있으면 "extra" 에 선언한다. 대부분 그림은 0개(빈 목록), 많아야 3개.
예: 몸 뒤에 완전히 가려져 안 보이는 반대쪽 팔·다리(걷기에서 흔들어야 함), 뒤로 돌려 숨긴 손, 공격 때 벌릴 입, 크게 펄럭일 때 드러날 망토 안감.
이미 보이는 부위, 조금만 가려진 부위(채우기가 메움), 애니에 안 쓰일 부위는 extra 가 아니다. 이 파이프라인이 새로 그리므로 원화와 화풍이 조금 다를 수 있다.
각 extra: name(영어 snake_case, 다른 파츠와 겹치지 않게), ko(한국어), what(영어: 무엇을 그릴지 — 모양·색·재질·방향, 원화 화풍대로),
ref(모양·색을 빌려 올 보이는 파츠 이름, 없으면 null), flip(ref 를 좌우 반전해 바탕으로 쓸지 true/false),
box([x0, y0, x1, y1] 원화 픽셀 좌표: 쉬는 자세에서 이 파츠가 놓일 자리, 앞 파츠 뒤에 거의 가려지게), attach(이 파츠가 자라나는 보이는 파츠 이름),
z(위 파츠들 z 와 같은 잣대, 소수 가능: 0.5 는 z 0 과 1 사이), rigid(true/false), why(한국어: 어느 애니에 왜 필요한지).
"""


def extra_on():
    return os.environ.get("QWEN_EXTRA_PARTS", "1").strip().lower() not in ("0", "false", "off", "no")


def clean_extras(rec, src_size, log=print):
    """클로드가 선언한 extra → pick 파츠 칸(extra: true, layers [])로. 이름 겹침·없는 ref·이상한 box 는 고치거나 버림, 최대 3개."""
    W, H = src_size
    names = {p["name"] for p in rec.get("parts") or []}
    out = []
    for e in (rec.get("extra") or [])[:3]:
        try:
            n = re.sub(r"[^a-z0-9_]", "_", str(e.get("name", "")).lower()).strip("_")
            if not n or n in names:
                n = (n or "extra") + "_x"
            x0, y0, x1, y1 = (float(v) for v in e.get("box"))
            x0, x1 = sorted((min(max(x0, 0), W), min(max(x1, 0), W)))
            y0, y1 = sorted((min(max(y0, 0), H), min(max(y1, 0), H)))
            if x1 - x0 < 8 or y1 - y0 < 8:
                raise ValueError("box too small")
            ref = e.get("ref") if e.get("ref") in names else None
            out.append({"name": n, "ko": e.get("ko") or n, "layers": [], "z": float(e.get("z", 0)), "extra": True,
                        "what": str(e.get("what") or n), "keep": str(e.get("what") or n), "complete": "",
                        "ref": ref, "flip": bool(e.get("flip")) and ref is not None, "box": [round(x0), round(y0), round(x1), round(y1)],
                        "attach": e.get("attach") if e.get("attach") in names else None, "rigid": bool(e.get("rigid")),
                        "why": e.get("why", ""), "pieces": []})
            names.add(n)
        except (TypeError, ValueError) as ex:
            log(f"  추가 파츠 무시: {e} ({ex})")
    return out


PICK_ZIMAGE = """

[Z-Image 채우기 모드, 11-30 — 위 규칙보다 이것이 우선]
이번엔 GPT 가 파츠를 다시 그리지 않는다. 파츠 = 고른 큐웬 레이어 픽셀 + 원화 픽셀이고, 가려져 모자란 곳만 로컬 인페인트가 채운다.
그래서 erase·not_draw 지시는 쓰이지 않는다(적어도 되지만 효과 없음). 대신:
- 원화의 보이는 픽셀은 덮는 파츠 중 z 가 가장 큰 파츠 것이 된다. 레이어를 고를 때 이 점을 생각한다.
- 한 레이어를 두 파츠 이상이 나눠 쓰면, 그 파츠마다 "pieces": [조각 번호] 를 적는다(경계 모델 조각, 번호 그림: {pieces}).
  그 레이어 픽셀은 가장 가까운 조각 파츠에 간다. 나눠 쓰는 레이어마다 pieces 를 비운 파츠는 많아야 하나(남은 몫을 가짐).
- keep 은 채우기 문구로 쓰인다(영어, 이 파츠 재질·색). complete 는 가려진 곳 설명.
각 파츠 칸에 "pieces" 를 더한다(혼자 쓰는 레이어만 쓰면 []).
"""


PICK_KEEP_BG = """

[배경 살리기 모드, 11-30 사용자 "배경도 포함해서" — 위 규칙 1 의 '바탕 덩어리 레이어는 쓰지 않는다' 보다 이것이 우선]
이 원화는 칸 전체가 배경으로 꽉 찬 카드 일러스트다. 배경을 지우지 말고 배경도 파츠로 살려 레이어에 넣는다.
- 배경 레이어(그림 뒤 색 면·방사선·하프톤·무늬·흩뿌려진 효과)는 skip 하지 말고 파츠로 쓴다. 이름은 bg_ 로 시작(bg_far, bg_rays, bg_fx 등), 배경 파츠는 1~4개,
  가장 뒤 배경이 가장 작은 z. 캐릭터 파츠(4~10개)와 따로 센다. 한 배경 파츠에 캐릭터 그림이 섞이면 안 된다(원화에서 캐릭터 몸이 차지한 자리는 큐웬이 배경을 이어 그려 둔 레이어를 쓴다).
- 배경 안에 캐릭터와 따로 움직일 표지(큰 화살표, 날아가는 금화, 뒤쪽 유령 그림자, 반짝임 무리 등)가 뚜렷하면 따로 파츠(bg_ 접두어)로 빼도 된다.
- 캐릭터가 가린 배경 자리는 complete 에 '배경 무늬를 이어서'라고 적는다. 배경 파츠는 움직이지 않는 땅 같은 것이라 애니는 거의 안 쓴다.
- 캐릭터 몸의 팔·손·머리카락 묶음·무기(의자) 는 큐웬이 몸통 한 조각에 섞지 않았는지 확인해서, 섞였다면 같은 레이어를 두 파츠가 나눠 쓰고 pieces 로 가른다. 팔과 몸통이 한 조각이면 안 된다.
"""


# 12-03: 큐웬 뒤 의미 자르기(split 단계)가 있으면 pick 은 레이어 고르기에 집중
PICK_SPLIT_NOTE = """

[다음 단계: 의미 자르기]
이 다음 split 단계에서 한 파츠에 붙은 여러 몸 부위(머리+몸통+꼬리, 다리 여럿)를 부위별로 따로 자른다(섬 번호·자르는 선).
그래서 여기서 레이어가 부위별로 안 나뉘어 있으면 억지로 나누지 말고, 같은 레이어(들)를 한 파츠로 두고 ko·keep 에 무엇이 들었는지 적는다.
"""


def shared_without_pieces(parts):
    use = {}
    for p in parts:
        for i in p.get("layers") or []:
            use.setdefault(int(i), []).append(p)
    return [i for i, ps in use.items() if len(ps) > 1 and sum(1 for p in ps if not p.get("pieces")) > 1]


def layer_stats(R):
    src = load_rgba(R / "source.png")
    sa = src[..., 3] > 128
    out = {}
    for i in range(n_layers(R)):
        a = load_rgba(R / "qwen" / f"layer_{i}_up.png")[..., 3] > 128
        ys, xs = np.nonzero(a)
        out[i] = {"px": int(a.sum()), "cover_src": round(float((a & sa).sum()) / max(int(sa.sum()), 1), 3),
                  "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None}
    return out


def st_pick(R):
    out = R / "pick.json"
    if out.exists():
        return jread(out)
    rd = jread(R / "read.json", {})
    NLr = n_layers(R)
    pr = PICK_PROMPT.format(
        extra=PICK_EXTRA if extra_on() else "", extra_json='"extra": [], ' if extra_on() else "",
        n=NLr, src=(R / "source.png").resolve(), sheet=(R / "qwen_sheet.jpg").resolve(),
        layers=", ".join(str((R / "qwen" / f"layer_{i}_up.png").resolve()) for i in range(NLr)),
        stats=json.dumps(layer_stats(R)), creature=rd.get("creature_ko", ""),
        anims="; ".join(f"{a['ko']}({a['name']}): {a.get('how', '')}" for a in rd.get("anims", [])))
    if FILL == "zimage":
        pr += PICK_ZIMAGE.format(pieces=(R / "bcount" / "pieces_overview.png").resolve())
    if os.environ.get("QWEN_KEEP_BG", "0") == "1":   # 카드 일러스트처럼 배경도 파츠로 살림 (기본 끔)
        pr += PICK_KEEP_BG
    if semantic_split.on() and not (R / "bcount" / "pieces.npy").exists():   # 경계 조각이 있으면 pick 이 조각으로 나눔
        pr += PICK_SPLIT_NOTE
    if (R / "pick_extra.txt").exists():   # 11-30: 고른 결과를 보고 고치라고 덧붙이는 말(다시 고르기 때)
        pr += "\n\n[고치기 지시]\n" + (R / "pick_extra.txt").read_text(encoding="utf-8")
    rec = ask_claude(pr, R, "pick")
    parts = rec.get("parts") or []
    assert 2 <= len(parts) <= 16, rec
    names = [p["name"] for p in parts]
    assert len(set(names)) == len(names), names
    if FILL == "zimage":   # 나눠 쓰는 레이어인데 조각을 안 준 파츠가 둘 이상이면 나눌 수 없음 → 한 번 더 분명히 물음
        bad = shared_without_pieces(parts)
        if bad:
            rec = ask_claude(pr + f"\n\n앞 답에서 레이어 {bad} 를 여러 파츠가 나눠 쓰는데 pieces 가 없는 파츠가 둘 이상이다. "
                                  f"나눠 쓰는 레이어마다 많아야 한 파츠만 pieces 를 비울 수 있다. 고쳐서 다시 답해라.", R, "pick2")
            parts = rec.get("parts") or []
            assert 2 <= len(parts) <= 14, rec
            names = [p["name"] for p in parts]
            assert len(set(names)) == len(names), names
    extras = clean_extras(rec, Image.open(R / "source.png").size, log=lambda *a: log(*a)) if extra_on() else []
    if extras:
        log(f"  추가 파츠 {len(extras)}개: " + ", ".join(f"{e['name']}({e['why']})" for e in extras))
    rec["extra"] = [e["name"] for e in extras]
    rec["parts"] = sorted(parts + extras, key=lambda p: p.get("z", 0))
    jwrite(out, rec)
    return rec


# ───────────────────────── 3b. split (의미 자르기, 12-03) ─────────────────────────
def st_split(R):
    """큐웬 레이어로 고른 파츠 중 여러 몸 부위가 붙은 것을 클로드가 부위별로 자름 (semantic_split.py). 결과는 pick.json 에 반영,
    원래 pick 은 pick_nosplit.json. 끄기 QWEN_SEMANTIC_SPLIT=0."""
    pick = jread(R / "pick.json")
    if pick.get("split_done"):
        return pick
    if not semantic_split.on():
        return pick
    jwrite(R / "pick_nosplit.json", pick)
    pf = R / "bcount" / "pieces.npy"
    src = load_rgba(R / "source.png")
    pieces = None
    if pf.exists():
        pieces = np.load(pf).astype(np.int32)
        if pieces.shape != src.shape[:2]:
            pieces = None
    new = semantic_split.run(R, pick, lambda pr, tag: ask_claude(pr, R, tag), src, font, pieces=pieces,
                             pieces_png=R / "bcount" / "pieces_overview.png", log=lambda *a: log(*a))
    jwrite(R / "pick.json", new)
    return new


# ───────────────────────── 4. gpt ─────────────────────────
COMMON = """
Rules:
- SAME framing, scale and position as image 1. Do not zoom, crop, centre or re-frame. Everything stays exactly where it is in image 1.
- Match the art style of image 1: same colours, same painting, and the same outline style around the outer edge of this part.
- No silhouette, no shadow blob, no flat background shape, no loose outline fragments, no stray specks or scratch strokes. Only the clean painted part.
- Do not omit any piece of this part. Do not draw anything that belongs to another part.
- Transparent background. No text."""


PRESERVE = """
Preserve the original (highest priority):
- Image 2 already contains the visible pixels of this part. Treat them as FINAL: copy them exactly (same shapes, colours, line thickness, shading, texture, edge) and do NOT redraw, restyle, smooth, recolour, resize or shift them.
- Only paint the missing / hidden area, and only as much as needed so the part is whole. Extend the existing shapes, lines and colours smoothly into the hidden area (continue the outline, keep the same palette and brush texture, keep the same pose and proportions).
- Do not change the pose, add new details, new objects, patterns, highlights or extra decoration. If unsure, make the hidden area plain and simple in the nearest existing colour.
- The result laid over image 1 at the same position must look like the same drawing, with no visible seam, change of style, or shifted outline."""


def part_prompt(p, all_names):
    others = [n for n in all_names if n != p["name"]]
    lines = [f"Image 1 is the finished character. Image 2 is a layer separated from it, same framing.",
             f"Output ONLY this animation part: {p['ko']} ({p['name']}) = {p['keep']}"]
    if p.get("complete"):
        lines.append(f"- Complete the areas that were hidden behind other parts, adding as little new drawing as possible: {p['complete']}")
    if p.get("erase"):
        lines.append(f"- Erase from image 2: {p['erase']}")
    nd = p.get("not_draw") or ", ".join(others)
    lines.append(f"- Do not draw these other parts (they are separate images): {nd}")
    return "\n".join(lines) + (PRESERVE if os.environ.get("QWEN_GPT_PRESERVE", "1") != "0" else "") + COMMON


def part_input(R, p, src):
    if not p.get("layers"):
        return src.copy()
    acc = Image.new("RGBA", (src.shape[1], src.shape[0]), (0, 0, 0, 0))
    for i in p["layers"]:
        acc.alpha_composite(Image.open(R / "qwen" / f"layer_{int(i)}_up.png").convert("RGBA"))
    a = np.array(acc)
    lm = semantic_split.label_mask(R, p, src.shape[:2])   # 의미 자르기로 나뉜 파츠는 제 몫만
    if lm is not None:
        a[~lm, 3] = 0
    return a


def gpt_call(R, name, prompt, img2, tag):
    """GPT 한 번 → parts/<name>.png. 호출 기록은 gpt_img 가 logs/gpt_api_spend.jsonl 에 남긴다."""
    import gpt_img
    src = load_rgba(R / "source.png")
    f = R / "parts" / name / tag
    f.mkdir(parents=True, exist_ok=True)
    to_square_white(img2).save(f / "part.png")
    (f / "prompt.txt").write_text(prompt, encoding="utf-8")
    for attempt in range(2):
        path, info, dead = gpt_img.edit(prompt, [R / "context.png", f / "part.png"], f, out_name="raw.png",
                                        model=GPT_MODEL, quality=GPT_QUALITY, size="1024x1024",
                                        background="transparent", keep_alpha=True)
        if dead:
            raise RuntimeError(dead)
        if path:
            g, removed = clean_part(from_gpt(path, src.shape))
            if (g[..., 3] > 128).sum() < 50:
                log(f"  {name}: GPT 가 빈 그림을 줌, 다시")
                continue
            Image.fromarray(g).save(R / "parts" / f"{name}.png")
            return {"ok": True, "specks_removed": removed, "info": info}
        log(f"  {name}: GPT 실패 {info}, 다시")
    return {"ok": False}


def st_zfill(R):
    """QWEN_FILL=zimage: GPT 대신 zfill.py (큐웬 레이어 + 원화 픽셀, 모자란 곳만 로컬 Z-Image). settings.IMG_PY 파이썬."""
    pick = jread(R / "pick.json")
    if all((R / "parts" / f"{p['name']}.png").exists() for p in pick["parts"]) and (R / "zfill.json").exists():
        return jread(R / "zfill.json")
    r = subprocess.run([IMG_PY, str(PIPE / "zfill.py"), str(R)], cwd=str(PIPE), capture_output=True, text=True,
                       encoding="utf-8", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    (R / "zfill_log.txt").write_text((r.stdout or "") + "\n[stderr]\n" + (r.stderr or ""), encoding="utf-8")
    if r.returncode or not (R / "zfill.json").exists():
        raise RuntimeError(f"Z-Image 채우기 실패: {(r.stderr or '')[-600:]}")
    rec = jread(R / "zfill.json")
    log(f"  Z-Image 채우기: 채운 {rec['filled_px_total']}px, 레이어에 없던 원화 {rec['lost_ratio']:.2%} 는 가까운 파츠로")
    return rec


def st_check_zimage(R):
    """Z-Image 모드 검사: 수치·앞뒤 순서만 (GPT 다시 부르기·클로드 검사 없음). 보이는 픽셀은 원화라 빠짐·어긋남은 작아야 정상."""
    out = R / "check.json"
    if out.exists():
        return jread(out)
    parts = parts_list(R, extras=False)   # 12-03: 추가 생성 파츠는 원화에 없던 것이라 빠짐·중복·MAE 에서 뺌 (extra 로 따로)
    m = metrics(R, parts)
    zrep = None
    try:
        import zorder
        if zorder.apply_pick(R, log=lambda *a: log("  " + " ".join(str(x) for x in a))):
            parts = parts_list(R, extras=False)
            m = metrics(R, parts)
        zrep = jread(R / "zorder.json")
    except Exception as e:
        log("  앞뒤 순서 맞추기 실패(건너뜀):", repr(e)[:200])
    make_sheet(R, parts_list(R), R / "parts_assembled.jpg")
    dup, miss = hard_issues(m)
    zf = jread(R / "zfill.json", {})
    rec = {"mode": "zimage", "final": m, "hard_left": {"dup": dup, "missing": miss},
           "filled_px_total": zf.get("filled_px_total"), "filled": {n: v.get("filled_ratio") for n, v in (zf.get("parts") or {}).items()},
           "zorder": {k: zrep.get(k) for k in ("fixed", "mae_before", "mae_after", "order_after")} if zrep else None,
           "extra": extra_stats(R)}
    jwrite(out, rec)
    log(f"  검사(Z-Image): 빠짐 {m['missing_ratio']:.2%} 어긋남 {m['mismatch_ratio']:.2%} 진짜 중복 {len(dup)} MAE {m['assembled_mae']}"
        + (f", 추가 생성 {len(rec['extra'])}개 {sum(v['px'] for v in rec['extra'].values())}px" if rec["extra"] else ""))
    return rec


def st_gpt(R):
    pick = jread(R / "pick.json")
    (R / "parts").mkdir(exist_ok=True)
    src = load_rgba(R / "source.png")
    if not (R / "context.png").exists():
        to_square_white(src).save(R / "context.png")
    load_gpt_key()
    names = [p["name"] for p in pick["parts"] if not p.get("extra")]
    todo = [p for p in pick["parts"] if not p.get("extra") and not (R / "parts" / f"{p['name']}.png").exists()]

    def one(p):
        return p["name"], gpt_call(R, p["name"], part_prompt(p, names), part_input(R, p, src), "r0")

    with ThreadPoolExecutor(6) as pool:
        res = dict(pool.map(one, todo))
    bad = [n for n, r in res.items() if not r.get("ok")]
    if bad:
        raise RuntimeError(f"GPT 실패 파츠 {bad}")
    log(f"  GPT 파츠 {len(todo)}개")
    if any(p.get("extra") and not (R / "parts" / f"{p['name']}.png").exists() for p in pick["parts"]):   # 추가 파츠는 로컬 Z-Image
        r = subprocess.run([IMG_PY, str(PIPE / "zfill.py"), str(R), "--extras-only"], cwd=str(PIPE), capture_output=True, text=True,
                           encoding="utf-8", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        (R / "extra_log.txt").write_text((r.stdout or "") + "\n[stderr]\n" + (r.stderr or ""), encoding="utf-8")
        if r.returncode:
            log(f"  추가 파츠 그리기 실패(빼고 계속): {(r.stderr or '')[-300:]}")


# ───────────────────────── 5. check ─────────────────────────
def parts_list(R, extras=True):
    pick = jread(R / "pick.json")
    return [p for p in pick["parts"] if (R / "parts" / f"{p['name']}.png").exists() and (extras or not p.get("extra"))]


def extra_stats(R):
    """추가 생성 파츠 수치(빠짐·중복·MAE 에선 뺌): 픽셀 수, 쉬는 자세에서 앞 파츠에 안 가려져 보이는 픽셀, 원화 실루엣 밖 픽셀."""
    allp = parts_list(R)
    out = {}
    src = load_rgba(R / "source.png")
    sa = cv2.dilate((src[..., 3] > 128).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    for i, p in enumerate(allp):
        if not p.get("extra"):
            continue
        a = load_rgba(R / "parts" / f"{p['name']}.png")[..., 3] > 128
        front = np.zeros(a.shape, bool)
        for q in allp[i + 1:]:
            front |= load_rgba(R / "parts" / f"{q['name']}.png")[..., 3] > 128
        out[p["name"]] = {"px": int(a.sum()), "visible_at_rest_px": int((a & ~front).sum()), "outside_source_px": int((a & ~sa).sum()),
                          "ref": p.get("ref"), "flip": p.get("flip"), "why": p.get("why", "")}
    return out


def assemble(R, parts):
    src = Image.open(R / "source.png")
    acc = Image.new("RGBA", src.size, (0, 0, 0, 0))
    for p in parts:
        acc.alpha_composite(Image.open(R / "parts" / f"{p['name']}.png").convert("RGBA"))
    return np.array(acc)


def metrics(R, parts):
    """중복(두 파츠가 같은 자리에 같은 그림) · 빠짐(원화에 있는데 조립에 없음) · 어긋남 · 바깥으로 넘침."""
    src = load_rgba(R / "source.png")
    sa = src[..., 3] > 128
    area_src = max(int(sa.sum()), 1)
    P = {p["name"]: load_rgba(R / "parts" / f"{p['name']}.png") for p in parts}
    A = {n: a[..., 3] > 128 for n, a in P.items()}
    B = {n: cv2.GaussianBlur(a[..., :3].astype(np.float32), (0, 0), 2) for n, a in P.items()}
    names = [p["name"] for p in parts]
    dups = []
    dupmask = np.zeros(sa.shape, bool)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ov = A[a] & A[b]
            if ov.sum() < 300:
                continue
            same = ov & (np.abs(B[a] - B[b]).mean(-1) < 30)
            k = int(same.sum())
            small = min(int(A[a].sum()), int(A[b].sum()))
            if k >= 400 and k / small >= 0.03:
                dups.append({"a": a, "b": b, "px": k, "of_smaller": round(k / small, 3)})
                dupmask |= same
    ass = assemble(R, parts)
    aa = ass[..., 3] > 128
    miss = sa & (ass[..., 3] < 64)
    diff = np.abs(cv2.GaussianBlur(ass[..., :3].astype(np.float32), (0, 0), 3)
                  - cv2.GaussianBlur(src[..., :3].astype(np.float32), (0, 0), 3)).mean(-1)
    wrong = sa & aa & (diff > 60)
    bad = (miss | wrong).astype(np.uint8)
    n, lab, stt, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(bad, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), 8)
    blobs = []
    for i in range(1, n):
        if stt[i, cv2.CC_STAT_AREA] >= area_src * 0.0025:
            x, y, w, h = (int(v) for v in stt[i, :4])
            blobs.append({"bbox": [x, y, x + w, y + h], "px": int(stt[i, cv2.CC_STAT_AREA]),
                          "missing_share": round(float(miss[lab == i].mean()), 2)})
    blobs.sort(key=lambda b: -b["px"])
    grow = cv2.dilate(sa.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    outside = aa & ~grow
    rest = np.abs(ass[..., :3].astype(np.int32) - src[..., :3].astype(np.int32)).mean(-1)
    m = {"parts": {nm: {"px": int(A[nm].sum())} for nm in names},
         "duplicates": dups,
         "missing_ratio": round(float(miss.sum()) / area_src, 4),
         "mismatch_ratio": round(float(wrong.sum()) / area_src, 4),
         "outside_ratio": round(float(outside.sum()) / area_src, 4),
         "assembled_mae": round(float(rest[sa & aa].mean()), 2) if (sa & aa).any() else None,
         "bad_blobs": blobs[:8]}
    # 눈으로 볼 그림: 원화 | 조립 | 문제 표시(빨강=빠짐, 노랑=다름, 자홍=중복, 파랑=바깥)
    H, W = sa.shape
    vis = (np.full((H, W, 3), 200, np.float32))
    al = ass[..., 3:4].astype(np.float32) / 255
    vis = ass[..., :3] * al + vis * (1 - al)
    over = vis.copy() * 0.45 + 120
    over[miss] = (230, 30, 30)
    over[wrong & ~miss] = (240, 210, 0)
    over[dupmask] = (220, 0, 220)
    over[outside] = (40, 90, 240)
    bgsrc = np.full((H, W, 3), 200, np.float32)
    s3 = src[..., 3:4].astype(np.float32) / 255
    bgsrc = src[..., :3] * s3 + bgsrc * (1 - s3)
    row = np.concatenate([bgsrc, vis, over], 1).astype(np.uint8)
    im = Image.fromarray(row)
    im.thumbnail((1800, 900))
    im.save(R / "check_view.jpg", quality=88)
    return m


REVIEW_PROMPT = """너는 스파인 파츠 검수자다. GPT 가 큐웬 레이어로 보정한 파츠를 검사한다. Read 도구로 직접 본다:
- 파츠 시트 + 원화 + 조립 결과 한 장: {sheet}
- 문제 표시(왼쪽 원화 | 가운데 조립 | 오른쪽 표시: 빨강=원화에 있는데 조립에 빠짐, 노랑=색·모양 다름, 자홍=두 파츠에 같은 그림 중복, 파랑=원화 밖으로 넘침): {view}
- 파츠 원본: {files}
수치: {metrics}
파츠 계획: {plan}

통과 기준 (사용자 11-29):
1. 어느 파츠에도 실루엣 덩어리·그림자 막·떨어진 외곽선 조각·잡티가 없다. 조립했을 때 실루엣이 안 보인다.
2. 같은 그림이 두 파츠에 중복되지 않는다. (아래 파츠가 위 파츠 뒤에 가려진 곳을 '다른 재질로' 채운 것은 정상이고 필요하다. 같은 부위 그림이 두 번 그려진 것만 중복)
3. 원화의 부위가 임의로 빠지지 않았다(조립이 원화와 같은 부위를 다 가진다). 작은 색 차이는 괜찮다.
4. 각 파츠는 원화 자리 그대로이고, 가려졌던 곳이 채워져 따로 움직여도 구멍이 안 난다.
수치 읽는 법:
- duplicates 의 of_smaller 가 0.5 이상이면 진짜 중복(작은 파츠 그림이 큰 파츠에 거의 통째로 또 있음) → 반드시 고친다: 큰 쪽 파츠 redo(그 부위를 빼고 가려졌던 곳을 채우라) 하거나, 작은 파츠가 따로 움직일 필요 없으면 drop.
  0.5 미만은 보통 같은 재질끼리 맞닿은 곳(나무 뒤 나무를 채운 곳)이라 그림을 보고 정말 같은 부위가 두 번 그려졌을 때만 고친다.
- bad_blobs 에서 missing_share 0.5 이상은 원화에 있는데 조립에서 빠진 조각이다 → 그 bbox 자리에 원화가 무엇인지 보고, 그 부위가 들어가야 할 파츠를 redo(그 부위를 포함하라) 하거나 add 로 새 파츠.
  새 파츠는 z 를 원화에서 그 부위 앞에 있는 것보다 크게(몸통 앞에 보이면 몸통보다 큰 z).
문제가 있는 파츠만 고친다. 고칠 땐 fix 에 GPT 에게 줄 영어 지시(무엇을 지우고/채우고/그리라, 자리는 원화의 어디인지)를 구체적으로 쓴다. base 는 지금 결과를 고칠 때 "part", 처음 레이어로 다시 받을 때 "layers".
빠진 부위가 어느 파츠에도 안 맞으면 add 에 새 파츠(파츠 계획과 같은 칸, layers [] 면 원화에서 그 부위만)를 넣는다. 쓸모없는 파츠(실루엣뿐 등)는 drop.
작은 흠 때문에 고치지 말 것: GPT 를 다시 부르면 돈이 든다. 사용자이 봤을 때 눈에 띌 문제만.

답은 설명 없이 JSON 하나만.
```json
{{"ok": true, "redo": [{{"name": "body", "base": "part", "fix": "..."}}], "add": [], "drop": [], "notes_ko": "한국어 한두 줄"}}
```"""


def hard_issues(m):
    dup = [d for d in m["duplicates"] if d["of_smaller"] >= 0.5]
    miss = [b for b in m["bad_blobs"] if b["missing_share"] >= 0.5]
    return dup, miss


def drop_contained_dups(R, m, rnd):
    """마지막 안전장치: 고쳐도 남은 진짜 중복은 작은 파츠가 큰 파츠에 85% 넘게 통째로 들어 있을 때만 작은 쪽을 뺀다
    (그림은 큰 파츠에 남으니 생략이 아니다). 나머지는 기록만."""
    pick = jread(R / "pick.json")
    byname = {p["name"]: p for p in pick["parts"]}
    dropped = []
    for d in sorted(m["duplicates"], key=lambda d: -d["of_smaller"]):
        if d["of_smaller"] < 0.85:
            continue
        a, b = d["a"], d["b"]
        if a in dropped or b in dropped:
            continue
        small = a if m["parts"][a]["px"] <= m["parts"][b]["px"] else b
        byname[small]["dropped"] = True
        (R / "parts" / f"{small}.png").rename(R / "parts" / f"{small}.dup_dropped{rnd}.png")
        dropped.append(small)
    if dropped:
        pick["parts"] = [p for p in pick["parts"] if not p.get("dropped")]
        jwrite(R / "pick.json", pick)
    return dropped


def st_check(R, max_rounds=3):
    """검사 → 고치기를 최대 max_rounds 번. 마지막에도 진짜 중복이 남으면 통째로 든 작은 파츠만 뺀다."""
    out = R / "check.json"
    if out.exists():
        return jread(out)
    hist = []
    src = load_rgba(R / "source.png")
    load_gpt_key()
    for rnd in range(max_rounds + 1):
        parts = parts_list(R, extras=False)
        m = metrics(R, parts)
        make_sheet(R, parts_list(R), R / "parts_assembled.jpg")
        if rnd == max_rounds:
            dropped = drop_contained_dups(R, m, rnd)
            if dropped:
                parts = parts_list(R, extras=False)
                m = metrics(R, parts)
                make_sheet(R, parts_list(R), R / "parts_assembled.jpg")
            hist.append({"round": rnd, "metrics": m, "review": f"마지막 수치만, 중복으로 뺀 파츠 {dropped}"})
            break
        pr = REVIEW_PROMPT.format(sheet=(R / "parts_assembled.jpg").resolve(), view=(R / "check_view.jpg").resolve(),
                                  files=", ".join(str((R / "parts" / f"{p['name']}.png").resolve()) for p in parts),
                                  metrics=json.dumps(m, ensure_ascii=False), plan=json.dumps(parts, ensure_ascii=False))
        rv = ask_claude(pr, R, f"review{rnd}")
        dup, miss = hard_issues(m)
        if (dup or miss) and not (rv.get("redo") or rv.get("add") or rv.get("drop")):
            # 사용자 '임의로 생략 금지'·'중복 금지' 는 눈에 안 띈다고 넘기지 않는다 → 한 번 더 분명히 묻는다
            more = (f"\n\n앞 답에서 고칠 것이 없다고 했지만 수치상 아직 남은 것이 있다: 진짜 중복 {json.dumps(dup)}, "
                    f"빠진 조각 {json.dumps(miss)}. 사용자 규칙상 작아도 생략·중복은 고친다. 각 조각이 원화의 무엇인지 보고 "
                    f"redo 나 add 로 고쳐라. 원화에서 실제로 비어 있는 곳(바탕)이라 고칠 게 없다면 그 bbox 와 이유를 notes_ko 에 적고 ok true.")
            rv2 = ask_claude(pr + more, R, f"review{rnd}b")
            log(f"  검사 {rnd} 다시 물음: redo={[r.get('name') for r in rv2.get('redo', [])]} add={[a.get('name') for a in rv2.get('add', [])]} | {rv2.get('notes_ko', '')}")
            rv = rv2
        hist.append({"round": rnd, "metrics": m, "review": rv})
        log(f"  검사 {rnd}: ok={rv.get('ok')} redo={[r.get('name') for r in rv.get('redo', [])]} add={[a.get('name') for a in rv.get('add', [])]} drop={rv.get('drop')} | {rv.get('notes_ko', '')}")
        if not rv.get("redo") and not rv.get("add") and not rv.get("drop"):
            dup, miss = hard_issues(m)
            if rv.get("ok") or not (dup or miss):
                hist.append({"round": rnd + 1, "metrics": m, "review": "통과"})
                break
        pick = jread(R / "pick.json")
        byname = {p["name"]: p for p in pick["parts"]}
        for d in rv.get("drop") or []:
            if d in byname:
                byname[d]["dropped"] = True
                (R / "parts" / f"{d}.png").rename(R / "parts" / f"{d}.dropped{rnd}.png")
        for a in rv.get("add") or []:
            if a.get("name") and a["name"] not in byname:
                a["added_round"] = rnd
                pick["parts"].append(a)
                byname[a["name"]] = a
        pick["parts"] = sorted([p for p in pick["parts"] if not p.get("dropped")], key=lambda p: p.get("z", 0))
        jwrite(R / "pick.json", pick)
        names = [p["name"] for p in pick["parts"]]
        jobs = []
        for r in rv.get("redo") or []:
            p = byname.get(r.get("name"))
            if not p or p.get("dropped"):
                continue
            base_part = r.get("base") == "part" and (R / "parts" / f"{p['name']}.png").exists()
            if base_part:
                img2 = load_rgba(R / "parts" / f"{p['name']}.png")
                prompt = (f"Image 1 is the finished character. Image 2 is the current version of one animation part, "
                          f"{p['ko']} ({p['name']}) = {p['keep']}, same framing.\nFix it: {r.get('fix', '')}\n"
                          f"- Keep everything else of this part as it is.\n- Do not draw these other parts: {p.get('not_draw') or ', '.join(n for n in names if n != p['name'])}" + COMMON)
            else:
                img2 = part_input(R, p, src)
                prompt = part_prompt(p, names) + f"\nAlso: {r.get('fix', '')}"
            jobs.append((p["name"], prompt, img2))
        for a in rv.get("add") or []:
            if a.get("name") in byname and not (R / "parts" / f"{a['name']}.png").exists():
                jobs.append((a["name"], part_prompt(a, names), part_input(R, a, src)))
        if not jobs:
            break
        with ThreadPoolExecutor(6) as pool:
            rs = list(pool.map(lambda j: (j[0], gpt_call(R, j[0], j[1], j[2], f"r{rnd + 1}")), jobs))
        log(f"  다시 받은 파츠 {[(n, r.get('ok')) for n, r in rs]}")
    parts = parts_list(R, extras=False)
    final = metrics(R, parts)
    dropped = drop_contained_dups(R, final, "end")
    if dropped:
        log(f"  고쳐도 남은 통째 중복 → 작은 파츠 뺌 {dropped}")
        parts = parts_list(R, extras=False)
        final = metrics(R, parts)
    # 11-30 사용자 "레이어 순서가 원화랑 일치하지 않는 부분": 겹친 곳에서 원화와 맞는 파츠를 앞으로 (zorder.py, 끄기 QWEN_ZORDER=0)
    zrep = None
    try:
        import zorder
        if zorder.apply_pick(R, log=lambda *a: log("  " + " ".join(str(x) for x in a))):
            parts = parts_list(R, extras=False)
            final = metrics(R, parts)
        zrep = jread(R / "zorder.json")
    except Exception as e:
        log("  앞뒤 순서 맞추기 실패(건너뜀):", repr(e)[:200])
    make_sheet(R, parts_list(R), R / "parts_assembled.jpg")
    dup, miss = hard_issues(final)
    rec = {"rounds": hist, "final": final, "dup_dropped": dropped, "hard_left": {"dup": dup, "missing": miss},
           "zorder": {k: zrep.get(k) for k in ("fixed", "mae_before", "mae_after", "order_after")} if zrep else None,
           "extra": extra_stats(R)}
    jwrite(out, rec)
    return rec


# ───────────────────────── 6. sheet ─────────────────────────
def on_grey(im, size):
    bg = Image.new("RGBA", im.size, (188, 188, 188, 255))
    bg.alpha_composite(im)
    return bg.convert("RGB").resize(size, Image.Resampling.LANCZOS)


def make_sheet(R, parts, path):
    """위: 파츠 시트(파츠마다 한 칸, 이름), 아래: 원화 | 보정 파츠 조립 (실루엣 레이어 없음)."""
    src = Image.open(R / "source.png").convert("RGBA")
    W, H = src.size
    ims = [Image.open(R / "parts" / f"{p['name']}.png").convert("RGBA") for p in parts]
    ass = Image.fromarray(assemble(R, [p for p in parts if not p.get("extra")]))
    cols = min(6, max(3, len(ims)))
    cw = 300
    ch = int(cw * H / W)
    rows = math.ceil(len(ims) / cols)
    big = int(cols * (cw + 12) / 2) - 18
    bh = int(big * H / W)
    sheet = Image.new("RGB", (cols * (cw + 12) + 12, rows * (ch + 46) + 16 + bh + 50), (24, 26, 30))
    d = ImageDraw.Draw(sheet)
    for i, (p, im) in enumerate(zip(parts, ims)):
        x, y = 12 + (i % cols) * (cw + 12), 10 + (i // cols) * (ch + 46)
        lab = f"{i + 1}. {p['ko']}" + (" (추가 생성)" if p.get("extra") else "")
        f22 = font(22)
        while d.textlength(lab, font=f22) > cw and len(lab) > 4:
            lab = lab[:-2] + "…"
        d.text((x, y), lab, fill=(255, 190, 80) if p.get("extra") else (240, 240, 240), font=f22)
        sheet.paste(on_grey(im, (cw, ch)), (x, y + 34))
        if p.get("extra"):   # 원화에 없던 파츠: 주황 테두리
            d.rectangle((x - 3, y + 31, x + cw + 2, y + 34 + ch + 2), outline=(255, 160, 40), width=3)
    y = rows * (ch + 46) + 16
    d.text((12, y), "원화", fill=(240, 240, 240), font=font(24))
    sheet.paste(on_grey(src, (big, bh)), (12, y + 36))
    nx = sum(1 for p in parts if p.get("extra"))
    d.text((12 + big + 24, y), f"보정 파츠 {len(parts) - nx}개 조립 (실루엣 레이어 없음)" + (f", 추가 생성 {nx}개 제외" if nx else ""),
           fill=(240, 240, 240), font=font(24))
    sheet.paste(on_grey(ass, (big, bh)), (12 + big + 24, y + 36))
    sheet.save(path, quality=88)


def st_sheet(R):
    try:   # 검사를 이미 지난 예전 run 도 --from sheet 로 앞뒤 순서를 맞추게 (zorder_done 이면 다시 안 함)
        import zorder
        zorder.apply_pick(R, log=lambda *a: log("  " + " ".join(str(x) for x in a)))
    except Exception as e:
        log("  앞뒤 순서 맞추기 실패(건너뜀):", repr(e)[:200])
    make_sheet(R, parts_list(R), R / "parts_assembled.jpg")


# ───────────────────────── 7. anim ─────────────────────────
ANIM_PROMPT = """너는 스파인 애니메이터다. 아래 파츠(각각 원화와 같은 크기 {W}x{H} 캔버스의 제자리 그림)를 뼈로 엮어 추천 애니 3개를 키프레임으로 만든다.
Read 도구로 직접 본다: 파츠 시트+조립 {sheet}, 원화 {src}, 파츠 원본 {files}
이 그림: {creature}
만들 애니 6개(이 순서, 이름 그대로): {anims}
파츠(뒤→앞 그리는 순서, 픽셀 좌표 x 오른쪽 y 아래): {parts}

규칙:
- 뼈 = 파츠 하나. pivot 은 그 파츠가 붙은 관절 자리(몸통은 발바닥 가운데, 돋은 장식은 밑동, 팔은 어깨, 눈은 눈 가운데 등) 픽셀 좌표.
  parent 는 붙어 다닐 파츠(없으면 null). 자식은 부모 변형을 그대로 따라간다. 부모 고리가 돌면 안 된다.
- 채널: rot(도, 화면에서 반시계가 +), tx·ty(픽셀, y 아래가 +), sx·sy(배율, 1=원래), alpha(0~1). 키는 [시간초, 값] 또는 [시간초, 값, "linear"](기본은 부드럽게).
  wave 는 잔흔들림용: {{"rot": [진폭, 주기초, 위상0~1]}} 처럼 채널마다 사인파를 더한다(대기·뒤따름에 좋음).
- 모든 애니는 t=0 과 끝에서 쉬는 자세(모든 채널 기본값, wave 는 끝에서 0이 되게 주기를 dur 의 약수로)여서 반복·이어 붙이기가 끊기지 않는다.
- 대기는 은은하게(회전 1~4도, 크기 1~3%), 공격·스킬·피격은 예비동작→동작→멈춤→되돌아옴이 보이게 크게(회전 10~30도, 이동 수십 픽셀, 눌림·늘어남 5~15%).
- 파츠가 관절에서 떨어져 틈이 보이거나 몸 밖으로 날아가지 않게. 겹친 파츠는 가려졌던 곳이 채워져 있어 조금 벌어져도 된다.
- 몸 전체가 움직이면 가장 아래 부모(몸통) 하나만 움직여 나머지가 따라오게.
- 이펙트 그림은 새로 만들지 않는다. 이 파츠들의 변형만.
- dur 는 1.0~3.0초.

답은 설명 없이 JSON 하나만.
```json
{{"bones": [{{"part": "body", "parent": null, "pivot": [500, 880]}}],
 "anims": [{{"name": "idle", "ko": "대기", "kind": "idle", "dur": 2.4, "how": "한국어 한 줄",
   "tracks": {{"body": {{"sy": [[0, 1], [1.2, 1.02], [2.4, 1]], "wave": {{"rot": [1.5, 2.4, 0]}}}}}}}}]}}
```"""


def part_geom(R, parts):
    g = []
    for p in parts:
        a = load_rgba(R / "parts" / f"{p['name']}.png")[..., 3] > 128
        ys, xs = np.nonzero(a)
        low = ys >= ys.max() - 0.12 * (ys.max() - ys.min() + 1)
        g.append({"name": p["name"], "ko": p["ko"], "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                  "centroid": [int(xs.mean()), int(ys.mean())], "bottom_mid": [int(np.median(xs[low])), int(ys.max())]})
    return g


# 11-30 사용자 "관절 및 리깅도 예전보다 오히려 부자연스러운 것 같아" → 기본은 11-24 사람 리거식(qwen_rig.py: 오퍼스 뼈·팔다리 3뼈·
# 땅 고정 IK·physics·늘어나는 메시·관절 캡·틈 메우기, rig.html 렌더). 결과는 R/rig/ 에, 영상·시트·수치는 R 로 복사.
# 예전 '뼈 = 파츠 하나, 통째 아핀' 은 QWEN_RIG=simple.
RIG_MODE = os.environ.get("QWEN_RIG", "human").strip().lower()
IMG_PY = settings.IMG_PY                           # torch·diffusers·playwright 있는 파이썬 (spine_parts·rig.html 렌더)


def human_rig_on():
    return RIG_MODE not in ("simple", "0", "off", "old")


def qwen_rig_call(R, start, stop):
    out = R / "rig"
    r = subprocess.run([IMG_PY, str(PIPE / "qwen_rig.py"), str(R), "--out", str(out), "--from", start, "--to", stop],
                       cwd=str(PIPE), capture_output=True, text=True, encoding="utf-8", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    with open(R / "rig_log.txt", "a", encoding="utf-8") as f:
        f.write(f"\n== {time.strftime('%H:%M:%S')} {start}->{stop}\n" + (r.stdout or "") + "\n[stderr]\n" + (r.stderr or ""))
    for ln in (r.stdout or "").splitlines()[-6:]:
        log("  " + ln)
    if r.returncode == 3:   # 애니 계획 승인 대기 (11-30, qwen_rig.anim) — 실패가 아니라 멈춤
        log(f"애니 계획 승인 대기: {out / 'anim_plan.json'} — 승인되면 anim_plan_ok.json 을 두고 --from anim")
        raise SystemExit(3)
    if r.returncode:
        raise RuntimeError(f"사람 리거식 리깅 실패({start}->{stop}): {(r.stderr or '')[-600:]}")
    return out


def st_anim(R, extra=""):
    if human_rig_on():
        out = R / "rig"
        if not ((out / "anim_edit.json").exists() and (out / "rig_project.json").exists()):
            # 뼈까지 이미 있으면(승인 대기 뒤 다시 돌림) 애니부터
            qwen_rig_call(R, "anim" if (out / "rig_bones.json").exists() else "prep", "seam")
        S = jread(out / "rig_project.json")
        rd = jread(R / "read.json", {})
        ko = {a["name"]: a.get("ko", "") for a in rd.get("anims") or []}
        rec = {"rig": "human", "rig_dir": str(out), "bones": len(S["bones"]),
               "anims": [{"name": n, "ko": ko.get(n, n), "dur": A.get("dur")} for n, A in S["anims"].items()]}
        jwrite(R / "anim_human.json", rec)
        return rec
    return st_anim_simple(R, extra)


def st_anim_simple(R, extra=""):
    out = R / "anim.json"
    if out.exists():
        return jread(out)
    parts = parts_list(R)
    src = Image.open(R / "source.png")
    rd = jread(R / "read.json", {})
    pr = ANIM_PROMPT.format(W=src.size[0], H=src.size[1], sheet=(R / "parts_assembled.jpg").resolve(),
                            src=(R / "source.png").resolve(),
                            files=", ".join(str((R / "parts" / f"{p['name']}.png").resolve()) for p in parts),
                            creature=rd.get("creature_ko", ""),
                            anims=json.dumps(rd.get("anims", [])[:6], ensure_ascii=False),
                            parts=json.dumps(part_geom(R, parts), ensure_ascii=False)) + extra
    rec = ask_claude(pr, R, "anim")
    validate_anim(rec, parts)
    jwrite(out, rec)
    return rec


def validate_anim(rec, parts):
    names = {p["name"] for p in parts}
    bones = {b["part"]: b for b in rec["bones"]}
    for n in names:
        if n not in bones:   # 빠진 뼈는 제자리 고정(부모 없음)으로
            rec["bones"].append({"part": n, "parent": None, "pivot": [0, 0]})
            bones[n] = rec["bones"][-1]
    for b in rec["bones"]:
        seen, cur = set(), b["part"]
        while cur:
            if cur in seen:
                raise RuntimeError(f"부모 고리 {b['part']}")
            seen.add(cur)
            cur = (bones.get(cur) or {}).get("parent")
            if cur and cur not in bones:
                raise RuntimeError(f"없는 부모 {cur}")
    assert len(rec["anims"]) >= 6, "애니 6개 아님"


# ───────────────────────── 8. render ─────────────────────────
def smooth(u):
    return u * u * (3 - 2 * u)


def key_val(keys, t, default):
    if not keys:
        return default
    ks = sorted(keys, key=lambda k: k[0])
    if t <= ks[0][0]:
        return float(ks[0][1])
    for a, b in zip(ks, ks[1:]):
        if a[0] <= t <= b[0]:
            u = (t - a[0]) / max(b[0] - a[0], 1e-6)
            if not (len(b) > 2 and b[2] == "linear"):
                u = smooth(u)
            return float(a[1]) + (float(b[1]) - float(a[1])) * u
    return float(ks[-1][1])


DEF = {"rot": 0.0, "tx": 0.0, "ty": 0.0, "sx": 1.0, "sy": 1.0, "alpha": 1.0}


def local_mat(tr, piv, t):
    v = {}
    for ch, d in DEF.items():
        v[ch] = key_val(tr.get(ch), t, d)
    for ch, w in (tr.get("wave") or {}).items():
        if ch in v and w:
            amp, per, ph = (list(w) + [0, 1, 0])[:3]
            v[ch] += float(amp) * math.sin(2 * math.pi * (t / max(float(per), 1e-3) + float(ph)))
    th = math.radians(v["rot"])
    c, s = math.cos(th), math.sin(th)
    RS = np.array([[c, s], [-s, c]]) @ np.diag([v["sx"], v["sy"]])
    px, py = piv
    M = np.eye(3)
    M[:2, :2] = RS
    M[:2, 2] = np.array([px + v["tx"], py + v["ty"]]) - RS @ np.array([px, py])
    return M, max(0.0, min(1.0, v["alpha"]))


class Rig:
    def __init__(self, R, parts, rec):
        self.R = R
        self.parts = parts
        self.P = {p["name"]: load_rgba(R / "parts" / f"{p['name']}.png") for p in parts}
        self.bones = {b["part"]: b for b in rec["bones"]}
        H, W = next(iter(self.P.values())).shape[:2]
        # 11-30 긴 소품 빙글 돌기처럼 긴 그림이 한 바퀴 돌면 칸 밖으로 잘려서, QWEN_PAD 로 여백 비율을 늘릴 수 있게 (기본 0.2 그대로)
        self.pad = int(float(os.environ.get("QWEN_PAD", "0.2")) * max(W, H))
        self.size = (W + 2 * self.pad, H + 2 * self.pad)

    def world(self, anim, t):
        tracks = anim.get("tracks") or {}
        cache = {}

        def w(n):
            if n in cache:
                return cache[n]
            b = self.bones.get(n) or {"pivot": [0, 0]}
            M, al = local_mat(tracks.get(n) or {}, b.get("pivot") or [0, 0], t)
            par = b.get("parent")
            if par and par in self.bones:
                PM, pal = w(par)
                M, al = PM @ M, al * pal
            cache[n] = (M, al)
            return cache[n]

        return {p["name"]: w(p["name"]) for p in self.parts}

    def frame(self, anim, t, bg=(210, 210, 210)):
        Wc, Hc = self.size
        img = np.empty((Hc, Wc, 3), np.float32)
        img[:] = bg
        acc_a = np.zeros((Hc, Wc), np.float32)
        T = np.array([[1, 0, self.pad], [0, 1, self.pad], [0, 0, 1]], float)
        for p in self.parts:
            M, al = self.world(anim, t)[p["name"]]
            lay = cv2.warpAffine(self.P[p["name"]], (T @ M)[:2].astype(np.float32), (Wc, Hc), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
            a = lay[..., 3:4].astype(np.float32) / 255 * al
            img = lay[..., :3] * a + img * (1 - a)
            acc_a = np.maximum(acc_a, a[..., 0])
        return img.astype(np.uint8), acc_a


def holes(alpha):
    """파츠 사이 좁은 틈(15px 닫기로 메워지는 빈 곳) 픽셀 수. 떨어진 덩어리 사이 넓은 바탕 틈은 안 셈."""
    m = (alpha > 0.5).astype(np.uint8)
    closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return int(((closed > 0) & (m == 0)).sum())


def label(img, text):
    im = Image.fromarray(img)
    bar = Image.new("RGB", (im.width, 64), (24, 26, 30))
    ImageDraw.Draw(bar).text((16, 12), text, fill=(240, 240, 240), font=font(34))
    out = Image.new("RGB", (im.width, im.height + 64))
    out.paste(bar, (0, 0))
    out.paste(im, (0, 64))
    return out


def ff_video(frdir, out_mp4, width=720):
    subprocess.run([FF, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(frdir / "%05d.png"),
                    "-vf", f"scale={width}:-2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", str(out_mp4)], check=True)


def ff_gif(mp4, gif, width=360):
    subprocess.run([FF, "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                    f"fps=15,scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer",
                    str(gif)], check=True)


def anim_sheet(R, rig, rec, path):
    anims = rec["anims"][:6]
    cols = 5
    Wc, Hc = rig.size
    tw = 300
    th = int(tw * Hc / Wc)
    sh = Image.new("RGB", (cols * (tw + 8) + 8, len(anims) * (th + 44) + 8), (24, 26, 30))
    d = ImageDraw.Draw(sh)
    for r, an in enumerate(anims):
        d.text((8, 8 + r * (th + 44)), f"{r + 1}. {an.get('ko')} ({an['name']}) {an.get('dur')}초", fill=(240, 240, 240), font=font(24))
        for c in range(cols):
            t = [0, 0.2, 0.4, 0.6, 0.8][c] * float(an.get("dur") or 2.0)
            fr, _ = rig.frame(an, t)
            sh.paste(Image.fromarray(fr).resize((tw, th)), (8 + c * (tw + 8), 8 + r * (th + 44) + 36))
    sh.save(path, quality=88)


ANIM_REVIEW = """너는 스파인 애니 검수자다. Read 로 본다: 애니 6개 대표 프레임(각 줄 = 한 애니, 0·20·40·60·80% 시점) {sheet}, 파츠 시트 {parts_sheet}, 틈이 가장 클 때 프레임(자홍 = 파츠 사이 좁은 빈 틈) {gaps}.
수치: {stats}  (gap_px_max = 쉬는 자세보다 새로 벌어진 좁은 틈 최대 픽셀 / rest_mae = 0초 프레임과 쉬는 자세 차이)
지금 애니 JSON: {anim}
보는 것: 파츠가 관절에서 떨어져 틈·구멍이 보이는지, 부위가 몸 밖으로 날아가는지, 동작이 이름·설명대로 읽히는지, 너무 약해 안 보이거나 너무 과한지.
문제가 눈에 띄면 같은 형식의 고친 애니 JSON 전체를 anim 에 넣는다(bones·anims 모두). 괜찮으면 anim 은 null.
```json
{{"ok": true, "anim": null, "notes_ko": "한국어 한 줄"}}
```"""


def render_all(R, rec, tag=""):
    parts = parts_list(R)
    for p in R.glob("gap_*.jpg"):
        p.unlink()
    rig = Rig(R, parts, rec)
    rest_alpha = rig.frame({"tracks": {}}, 0)[1]
    rest_holes = holes(rest_alpha)
    stats = {}
    frall = R / "_frames_all"
    shutil.rmtree(frall, ignore_errors=True)
    frall.mkdir()
    k_all = 0
    for idx, an in enumerate(rec["anims"][:6]):
        dur = float(an.get("dur") or 2.0)
        n = max(2, int(round(dur * FPS)))
        loops = 3 if an.get("kind") == "idle" or an["name"] == "idle" else 2
        fr = R / f"_frames_{an['name']}"
        shutil.rmtree(fr, ignore_errors=True)
        fr.mkdir()
        gap = 0
        f0, _ = rig.frame(an, 0)
        rest_img, _ = rig.frame({"tracks": {}}, 0)
        mae0 = float(np.abs(f0.astype(int) - rest_img.astype(int)).mean())
        for i in range(n):
            img, al = rig.frame(an, i / FPS)
            if i % 4 == 0:
                g = holes(al) - rest_holes
                if g > gap:
                    gap = g
                    m = (al > 0.5).astype(np.uint8)
                    cl = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
                    v = img.copy()
                    v[(cl > 0) & (m == 0)] = (255, 0, 255)
                    gv = Image.fromarray(v)
                    gv.thumbnail((900, 900))
                    gv.save(R / f"gap_{an['name']}.jpg", quality=85)
            Image.fromarray(img).save(fr / f"{i:05d}.png")
        for L in range(loops):
            for i in range(n):
                lab = label(np.array(Image.open(fr / f"{i:05d}.png")), f"{idx + 1}/3  {an.get('ko', '')} ({an['name']})")
                lab.save(frall / f"{k_all:05d}.png")
                k_all += 1
        # 애니 하나짜리 mp4 (반복) + gif
        loopdir = R / f"_loop_{an['name']}"
        shutil.rmtree(loopdir, ignore_errors=True)
        loopdir.mkdir()
        for L in range(loops):
            for i in range(n):
                shutil.copy2(fr / f"{i:05d}.png", loopdir / f"{L * n + i:05d}.png")
        ff_video(loopdir, R / f"{an['name']}.mp4")
        ff_gif(R / f"{an['name']}.mp4", R / f"{an['name']}.gif")
        shutil.rmtree(loopdir, ignore_errors=True)
        shutil.rmtree(fr, ignore_errors=True)
        stats[an["name"]] = {"gap_px_max": int(gap), "rest_mae": round(mae0, 2), "dur": dur}
    ff_video(frall, R / "anims3.mp4")
    shutil.rmtree(frall, ignore_errors=True)
    anim_sheet(R, rig, rec, R / "anim_sheet.jpg")
    return stats


def st_render(R, review=True):
    if human_rig_on():
        out = R / "rig"
        done = R / "anims3.mp4"
        if done.exists() and (R / "render_stats.json").exists() and done.stat().st_mtime > (out / "rig_project.json").stat().st_mtime:
            return jread(R / "render_stats.json")
        qwen_rig_call(R, "render", "render")
        names = [a["name"] for a in (jread(R / "anim_human.json") or {}).get("anims", [])]
        for f in ["anims3.mp4", "anim_sheet.jpg", "render_stats.json", "skeleton_anim.json"] + [f"{n}.mp4" for n in names] + [p.name for p in out.glob("gap_*.jpg")]:
            if (out / f).exists():
                shutil.copy2(out / f, R / f)
        for n in names:   # 폰·검사용 gif
            if (R / f"{n}.mp4").exists():
                try:
                    ff_gif(R / f"{n}.mp4", R / f"{n}.gif")
                except Exception as e:
                    log("  gif 실패", n, e)
        return jread(R / "render_stats.json")
    return st_render_simple(R, review)


def st_render_simple(R, review=True):
    done = R / "anims3.mp4"
    if done.exists() and (R / "render_stats.json").exists() and done.stat().st_mtime > (R / "anim.json").stat().st_mtime:
        return jread(R / "render_stats.json")
    rec = jread(R / "anim.json")
    stats = render_all(R, rec)
    rv = None
    if review and not (R / "anim_review.json").exists():
        pr = ANIM_REVIEW.format(sheet=(R / "anim_sheet.jpg").resolve(), parts_sheet=(R / "parts_assembled.jpg").resolve(),
                                gaps=", ".join(str(p.resolve()) for p in sorted(R.glob("gap_*.jpg"))) or "(없음)",
                                stats=json.dumps(stats), anim=json.dumps(rec, ensure_ascii=False))
        rv = ask_claude(pr, R, "anim_review")
        log(f"  애니 검사: ok={rv.get('ok')} {rv.get('notes_ko', '')}")
        if rv.get("anim"):
            try:
                validate_anim(rv["anim"], parts_list(R))
                shutil.copy2(R / "anim.json", R / "anim_v1.json")
                jwrite(R / "anim.json", rv["anim"])
                stats = render_all(R, rv["anim"])
            except Exception as e:
                log("  고친 애니를 못 씀, 처음 것 유지", e)
        jwrite(R / "anim_review.json", {"review": rv, "stats": stats})
    jwrite(R / "render_stats.json", stats)
    return stats


# ───────────────────────── 9. send ─────────────────────────
def gpt_spend(R):
    tot, n = 0.0, 0
    for p in (R / "parts").rglob("gpt_api.json"):
        j = jread(p, {})
        if "usd" in j:
            tot += j["usd"]
            n += 1
    return round(tot, 3), n


def summary_line(R, name):
    rec = jread(R / ("anim_human.json" if human_rig_on() and (R / "anim_human.json").exists() else "anim.json"), {})
    an = " · ".join(f"{a.get('ko')}({a['name']})" for a in rec.get("anims", [])[:6])
    return f"{name}: 큐웬→GPT 보정 파츠 {len(parts_list(R))}개, 애니 6개 = {an}"


def st_send(R, name, again=False):
    """Optional notify hook (--send). Runs the command in SEND_HOOK once per result file: <SEND_HOOK> <file> <caption>.
    Example: SEND_HOOK="python my_notify.py". Nothing is sent anywhere unless you configure it."""
    if (R / "sent.txt").exists() and not again:
        return
    hook = settings.get("SEND_HOOK")
    if not hook:
        log("  send: SEND_HOOK not set, skipped")
        return
    import shlex
    line = summary_line(R, name)
    for f, cap in ((R / "parts_assembled.jpg", f"{name} parts sheet"), (R / "anims3.mp4", line)):
        if not f.exists():
            continue
        r = subprocess.run(shlex.split(hook, posix=os.name != "nt") + [str(f), cap], capture_output=True, text=True,
                           encoding="utf-8", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        log("  sent", f.name, (r.stdout or r.stderr or "").strip()[-160:])
    (R / "sent.txt").write_text(time.strftime("%Y-%m-%d %H:%M ") + line, encoding="utf-8")


# ───────────────────────── 실행 ─────────────────────────
def load_jobs():
    return {j["name"]: j for j in jread(settings.get("QSR_JOBS", str(PIPE / "jobs.json")), [])}


def ensure_alpha(im, pad=24):
    """원화에 투명 배경이 없으면(흰 바탕 그림 등) rembg isnet-anime 로 배경을 빼고 그림 둘레로 자른다. 끄기 QSR_MATTE=0."""
    a = np.array(im.convert("RGBA"))
    if (a[..., 3] < 250).mean() > 0.01 or settings.get("QSR_MATTE", "1") == "0":
        return Image.fromarray(a)
    try:
        from rembg import new_session, remove
    except ImportError as e:
        raise RuntimeError("source has no transparent background: install rembg (or give an RGBA image)") from e
    m = np.array(remove(Image.fromarray(a[..., :3]), session=new_session("isnet-anime"), only_mask=True)).astype(np.float32) / 255
    a[..., 3] = (np.clip((m - 0.1) / 0.8, 0, 1) * 255).astype(np.uint8)
    ys, xs = np.nonzero(a[..., 3] > 16)
    y0, y1 = max(0, ys.min() - pad), min(a.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(a.shape[1], xs.max() + pad)
    log(f"  배경 빼기(rembg isnet-anime): {a.shape[1]}x{a.shape[0]} → {x1 - x0}x{y1 - y0}")
    return Image.fromarray(a[y0:y1, x0:x1])


def run_one(name, src=None, layers_from=None, start="read", stop="render", send=False, redo=False):
    job = load_jobs().get(name, {"name": name})
    src = src or job.get("src")
    layers_from = layers_from or job.get("layers_from")
    R = run_dir(name)
    if not (R / "source.png").exists() and not src:
        raise SystemExit(f"{name}: no source image (--src or jobs.json src)")
    R.mkdir(parents=True, exist_ok=True)
    if not (R / "source.png").exists():
        ensure_alpha(Image.open(src)).save(R / "source.png")
    status = jread(R / "status.json", {"stages": {}})
    i0, i1 = STAGES.index(start), STAGES.index(stop)
    if redo:   # --from 으로 이 단계부터 다시: 이후 단계 결과는 지우지 않고 .old_시각 으로 옮겨 둔다
        # --from anim after the plan gate: keep rig/ (bones and the approved anim_plan_ok.json) and only set the
        # finished animation aside, so approving does not re-rig from scratch. --from pick/gpt/... still redoes rig/.
        keep_rig = start == "anim" and human_rig_on() and (R / "rig" / "rig_bones.json").exists()
        if keep_rig and (R / "rig" / "anim_edit.json").exists():
            (R / "rig" / "anim_edit.json").rename(R / "rig" / f"anim_edit.json.old_{time.strftime('%H%M%S')}")
        for st in STAGES[i0:]:
            for f in {"pick": ["pick.json"], "check": ["check.json"],
                      "anim": ["anim.json", "anim_review.json", "anim_human.json"] + ([] if keep_rig else ["rig"]),
                      "render": ["anim_review.json"]}.get(st, []):
                if (R / f).exists():
                    (R / f).rename(R / f"{f}.old_{time.strftime('%H%M%S')}")
            if st == "gpt" and FILL == "zimage" and (R / "zfill.json").exists():
                (R / "zfill.json").rename(R / f"zfill.json.old_{time.strftime('%H%M%S')}")
            if st == "split" and (R / "pick_nosplit.json").exists() and start == "split":
                (R / "pick.json").write_text((R / "pick_nosplit.json").read_text(encoding="utf-8"), encoding="utf-8")   # 자르기 전 pick 으로
            if st in ("pick", "split") and (R / "split").exists():
                (R / "split").rename(R / f"split.old_{time.strftime('%H%M%S')}")
            if st == "pick" and (R / "pick_nosplit.json").exists():
                (R / "pick_nosplit.json").rename(R / f"pick_nosplit.json.old_{time.strftime('%H%M%S')}")
            if st == "count" and (R / "bcount").exists():
                (R / "bcount").rename(R / f"bcount.old_{time.strftime('%H%M%S')}")
            if st == "gpt" and (R / "parts").exists():
                (R / "parts").rename(R / f"parts.old_{time.strftime('%H%M%S')}")
    for st in STAGES[i0:i1 + 1]:
        if st == "send" and not send:
            continue
        t0 = time.time()
        log(f"[{name}] {st}")
        if st == "read":
            st_read(R, job)
        elif st == "count":
            if not LAYERS_AUTO:
                continue
            st_count(R, job)
        elif st == "qwen":
            st_qwen(R, job, layers_from)
        elif st == "pick":
            st_pick(R)
        elif st == "split":
            st_split(R)
        elif st == "gpt":
            st_zfill(R) if FILL == "zimage" else st_gpt(R)
        elif st == "check":
            st_check_zimage(R) if FILL == "zimage" else st_check(R)
        elif st == "sheet":
            st_sheet(R)
        elif st == "anim":
            st_anim(R)
        elif st == "render":
            st_render(R)
        elif st == "send":
            st_send(R, name, again=redo)
        status["stages"][st] = {"done": time.strftime("%H:%M:%S"), "sec": round(time.time() - t0)}
        usd, n = gpt_spend(R)
        status["gpt_usd"], status["gpt_calls"] = usd, n
        jwrite(R / "status.json", status)
    return R


def estimate(n_images, gpt_calls_per_image=None, gpu_hr=0.89):
    """예상 비용: 큐웬 클라우드(준비 8분 + 장당 4분) + GPT(장당 파츠 10개 안팎 + 검사 뒤 다시 부름 = 11-29 실측 약 15번)."""
    calls = 0.0 if FILL == "zimage" else (gpt_calls_per_image or 15.0)   # Z-Image 모드는 GPT 안 부름
    cloud_min = 8 + 4 * n_images                                          # 8레이어 기준 (경계 흐름은 cloud_batch 가 레이어 수로 다시 셈)
    rec = {"time": time.strftime("%Y-%m-%d %H:%M"), "kind": "estimate", "images": n_images,
           "cloud_min": cloud_min, "cloud_usd": round(cloud_min / 60 * gpu_hr, 2),
           "gpt_calls": round(calls * n_images), "gpt_usd": round(calls * n_images * GPT_USD, 2)}
    rec["total_usd"] = round(rec["cloud_usd"] + rec["gpt_usd"], 2)
    COST_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(COST_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("names", nargs="*")
    ap.add_argument("--src")
    ap.add_argument("--layers-from")
    ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--to", dest="stop", default="render")
    ap.add_argument("--send", action="store_true")
    ap.add_argument("--calls", type=float)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.cmd == "run":
        run_one(a.names[0], a.src, a.layers_from, a.start or "read", a.stop, a.send, redo=bool(a.start))
    elif a.cmd == "qwen-batch":
        print(json.dumps(qwen_batch(a.names, dry_run=a.dry), ensure_ascii=False))
    elif a.cmd == "plan":   # 돈 안 드는 드라이런: 단계·레이어 수·채우기 방식·예상 비용만 찍음 (count 결과가 있으면 그 수)
        for n in a.names or list(load_jobs()):
            R = run_dir(n)
            job = load_jobs().get(n, {})
            print(json.dumps({"name": n, "run_dir": str(R), "bflow": BFLOW, "layers_auto": LAYERS_AUTO, "fill": FILL,
                              "layers": n_layers(R, job), "count_done": (R / "bcount" / "boundary_count.json").exists(),
                              "qwen_have": len(layer_files(R / "qwen")), "stages": STAGES,
                              "rig": RIG_MODE, "anim_gate": os.environ.get("QWEN_ANIM_GATE", "1"),
                              "qwen_runner": dict(zip(("runner", "offload", "why"), pick_runner()))}, ensure_ascii=False))
    elif a.cmd == "estimate":
        print(json.dumps(estimate(int(a.names[0]) if a.names else len(load_jobs()), a.calls), ensure_ascii=False))
    elif a.cmd == "all":
        jobs = load_jobs()
        names = a.names or list(jobs)
        todo = [n for n in names if not (run_dir(n) / "anims3.mp4").exists()]
        est = estimate(len(todo), a.calls or 15)
        print("남은", len(todo), "장 예상", json.dumps(est, ensure_ascii=False))
        if not a.yes:
            sys.exit("돈이 드는 단계라 --yes 를 붙여야 돌아요 (위 예상 비용 확인)")
        for n in names:
            run_one(n, start="read", stop="count")   # count 는 QWEN_LAYERS_AUTO=1 일 때만 돎
        need = [n for n in names if not jobs[n].get("layers_from")]
        qwen_batch(need)
        for n in names:
            try:
                run_one(n, layers_from=jobs[n].get("layers_from"), start="qwen", stop="send" if a.send else "render", send=a.send)
            except Exception as e:
                log(f"[{n}] 실패: {e!r}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
