r"""OpenAI 이미지 API(gpt-image-2, /v1/images/edits)로 그림 고치기 — 스파인 그림 생성 (2026-11-16 사용자 "API 키, 낮은 화질로").

edit(prompt, images, cwd, out_name) → (저장된 그림 경로 | None, 기록 글, 막힘 이유 | "")
- 키: 환경 변수 SPINE_OPENAI_KEY 또는 %USERPROFILE%\.config\spine\openai_key.txt (기록·로그에 키를 남기지 않음)
- 화질 SPINE_GPT_QUALITY(기본 low: low|medium|high), 모델 SPINE_GPT_IMAGE_MODEL(기본 gpt-image-2), 크기 auto
- 크레딧·결제 한도·키 오류(401/429 quota/402)면 막힘 이유를 돌려주고 이 프로세스에선 다시 안 부름(DEAD).
- 쓴 토큰·값(달러 짐작)은 <cwd>/gpt_api.json, 누적은 RUNS_DIR/gpt_api_spend.jsonl
"""
import base64, json, os, threading, time
from pathlib import Path

import requests

MODEL = os.environ.get("SPINE_GPT_IMAGE_MODEL", "gpt-image-2.6-flare")   # 11-19 2.6 으로 올림   # 11-16 2.5: flare 빠름(2보다 ~25% 빠름), sunburst 고화질·투명 배경, 값은 2와 같음
QUALITY = os.environ.get("SPINE_GPT_QUALITY", "low")
KEY_FILE = __import__("settings").path_or_none("OPENAI_KEY_FILE") or Path("~/.config/spine/openai_key.txt").expanduser()
SPEND_LOG = __import__("settings").RUNS / "gpt_api_spend.jsonl"
# 달러 / 100만 토큰 (2026-11 공식 가격표: 그림 입력 8, 그림 출력 30, 글 입력 5)
PRICE = {"text_in": 5.0, "image_in": 8.0, "image_out": 30.0}
DEAD = ""
_lock = threading.Lock()
# GPT(·그록) 그림을 부르는 단계 (11-16 21:00 사용자 "파티클 같은 추가 파츠 생성 시에만 gpt 가 호출되게"):
# extra(기본) = 그림에 없던 추가 파츠(파티클·이펙트, extra_parts.py)만. 마스크 다듬기·정삭·레이어는 로컬(SAM·Z-Image)로.
# all = 예전처럼 모든 단계에서.
# 11-16 21:28 사용자: 드러나는 곳 채우기(exposure.py)에서 '많이 드러나는' 파츠도 GPT → 기본 extra,exposure.
# 쉼표로 여럿 (예: extra 만 = 드러나는 곳도 GPT 안 씀 → 로컬 Z-Image).
SCOPE = os.environ.get("SPINE_GPT_SCOPE", "extra,exposure").lower()


GPT_ON = os.environ.get("SPINE_GPT", "0") == "1"   # 11-19 12:27 사용자 "gpt생성은 이제 빼줘": 기본 끔, 켜기 SPINE_GPT=1


def scope_ok(stage):
    """stage: extra | exposure | mask | finish | layers"""
    if not GPT_ON:
        return False
    st = {x.strip() for x in SCOPE.split(",")}
    return "all" in st or stage in st


def _key():
    k = os.environ.get("SPINE_OPENAI_KEY", "").strip()
    if not k and KEY_FILE.exists():
        k = KEY_FILE.read_text(encoding="utf-8").strip()
    return k


def available():
    return GPT_ON and bool(_key()) and not DEAD


def _cost(u):
    d = (u or {}).get("input_tokens_details") or {}
    ti, ii = d.get("text_tokens", 0), d.get("image_tokens", 0)
    out = (u or {}).get("output_tokens", 0)
    return round((ti * PRICE["text_in"] + ii * PRICE["image_in"] + out * PRICE["image_out"]) / 1e6, 4)


def edit(prompt, images, cwd, out_name="gpt_raw.png", timeout=600, quality=None, model=None, keep_alpha=False, size=None, background=None):
    global DEAD
    if DEAD:
        return None, "", DEAD
    key = _key()
    if not key:
        return None, "", "OpenAI API 키 없음"
    cwd = Path(cwd)
    out = cwd / out_name
    body = prompt.replace("Use your image generation tool (gpt-image-2) once.", "").replace(
        "Use your image generation tool (gpt-image-2) to make", "Make")
    body = body.replace("Do not write code. Reply with the saved image path only.", "").replace(
        "Do not write any code; call the image tool once, then reply with the saved image path only.", "").strip()
    files = []
    try:
        for p in images:
            pth = Path(p) if os.path.isabs(str(p)) else cwd / p
            files.append(("image[]", (pth.name, open(pth, "rb"), "image/png")))
        data = {"model": model or MODEL, "prompt": body, "quality": quality or QUALITY, "size": size or "auto", "n": "1"}
        if background:   # transparent = 투명 배경 RGBA (레이어 받기, 11-16)
            data["background"] = background; data["output_format"] = "png"
        t0 = time.time()
        r = requests.post("https://api.openai.com/v1/images/edits", headers={"Authorization": f"Bearer {key}"},
                          data=data, files=files, timeout=timeout)
        sec = round(time.time() - t0, 1)
    except Exception as e:
        return None, f"API 호출 실패 {e!r}", ""
    finally:
        for _, (_, fh, _) in files:
            fh.close()
    try:
        j = r.json()
    except Exception:
        j = {"error": {"message": r.text[:500]}}
    if r.status_code != 200 or not j.get("data"):
        err = (j.get("error") or {})
        msg = f"HTTP {r.status_code} {err.get('code') or ''} {err.get('message') or ''}".strip()
        (cwd / "gpt_api.json").write_text(json.dumps({"error": msg, "sec": sec}, ensure_ascii=False), encoding="utf-8")
        if r.status_code in (401, 402, 403) or "quota" in msg.lower() or "billing" in msg.lower():
            with _lock:
                DEAD = "GPT API 막힘: " + msg[:200]
            return None, msg, DEAD
        return None, msg, ""
    out.write_bytes(base64.b64decode(j["data"][0]["b64_json"]))
    if not keep_alpha:   # sunburst 는 투명 배경 RGBA 로 줌 → 흰 바탕에 얹어 예전처럼 RGB (레이어로 받을 땐 keep_alpha=True)
        from PIL import Image
        im = Image.open(out)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im)
            bg.convert("RGB").save(out)
    u = j.get("usage") or {}
    info = {"model": model or MODEL, "quality": quality or QUALITY, "sec": sec, "usage": u, "usd": _cost(u), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "dir": str(cwd)}
    (cwd / "gpt_api.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        SPEND_LOG.parent.mkdir(parents=True, exist_ok=True)
        with _lock, open(SPEND_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(info, ensure_ascii=False) + "\n")
    except Exception:
        pass
    return str(out), f"GPT API {info['quality']} {sec}초 ${info['usd']}", ""
