# qwen-spine-rig

<p align="center"><img src="docs/img/hero.gif" width="600" alt="lantern_bot 애니메이션 6개: idle, move, attack, skill, hit, death"></p>

**2D 캐릭터 그림 한 장**을 **스파인식 파츠와 뼈대**로 바꾸는 파이프라인입니다.
Qwen-Image-Layered 가 그림을 레이어로 나누고, 클로드가 파츠를 고르고 이름을 붙이며, Z-Image Turbo 가 가려진 곳을 채우고,
클로드가 뼈를 심습니다(팔다리 3뼈·IK·physics·늘어나는 메시). 애니메이션은 계획을 사람이 승인한 뒤에만 만듭니다.

[English README](README.md)

**[브라우저에서 바로 보기](https://jaewonjung6446.github.io/qwen-spine-rig/)** (설치 없이 리깅·애니메이션 페이지 체험) · 내 그림은 로컬 [웹 화면](#웹-화면)으로

| 원화 | 큐웬 레이어 | 뼈 |
|---|---|---|
| <img src="examples/lantern_bot/source.png" height="300"> | <img src="examples/lantern_bot/qwen_sheet.jpg" height="300"> | <img src="examples/lantern_bot/zimage/rig_bones.png" height="300"> |

참고: 이번 실행에서 애니 포함 스파인 4.2 JSON 내보내기는 실패했습니다(영상·GIF는 정상, 기본 자세 `skeleton.json`은 들어 있음). 애니별 틈 수치는 `examples/lantern_bot/zimage/anims/render_stats.json`.

## 흐름

```mermaid
flowchart LR
    subgraph S1["1 · 레이어"]
        direction TB
        SRC["source.png"] --> READ["<b>read</b> · 클로드<br/>큐웬용 설명, 몸 설명,<br/>애니 6개 제안"]
        READ --> COUNT["<b>count</b> · 선택<br/>레이어 수 4~12"]
        COUNT --> QWEN["<b>qwen</b> · 클라우드 GPU<br/>Qwen-Image-Layered<br/>→ RGBA 레이어 N장"]
    end
    subgraph S2["2 · 파츠"]
        direction TB
        PICK["<b>pick</b> · 클로드<br/>레이어 → 파츠 이름,<br/>앞뒤 순서"] --> FILL["<b>fill</b> · 로컬 GPU<br/>원화 픽셀 +<br/>Z-Image 인페인트"]
        FILL --> CHECK["<b>check</b><br/>빠짐·중복·MAE,<br/>앞뒤 순서 고치기"]
        CHECK --> SHEET["<b>sheet</b><br/>parts_assembled.jpg"]
    end
    subgraph S3["3 · 리깅과 애니"]
        direction TB
        RIG["<b>anim</b> · 클로드 뼈<br/>팔다리 3뼈, IK,<br/>physics, 메시"] --> PLAN{{"애니 계획<br/>여기서 멈춤"}}
        PLAN -- "spine.py approve" --> RENDER["<b>render</b><br/>애니별 mp4·gif,<br/>스파인 4.2 JSON"]
    end
    S1 --> S2 --> S3
```

| 단계 묶음 | 결과 폴더에 생기는 파일 |
|---|---|
| 1 · 레이어 | `read.json`, `bcount/`, `qwen/layer_*.png`, `qwen_sheet.jpg` |
| 2 · 파츠 | `pick.json`, `parts/*.png`, `zfill.json`, `check.json`, `parts_assembled.jpg` |
| 3 · 리깅과 애니 | `rig/rig_bones.png`, `rig/spine/skeleton.json`, `rig/anim_plan.json` → 승인 뒤 `*.mp4`, `rig/skeleton_anim.json` |

## 빠른 시작

```bash
git clone <저장소> && cd qwen-spine-rig
python -m venv .venv && .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m playwright install chromium                     # 또는 설치된 크롬 사용(playwright_channel = "chrome")
copy config.example.toml config.toml                      # 필요하면 경로 수정
set RUNPOD_API_KEY=...                                    # 큐웬용 클라우드 GPU
claude --version                                          # 로그인된 Claude Code CLI (구독 또는 API 키)

python spine.py my_char.png          # 그림 → 파츠 → 뼈, 애니 계획에서 멈춤 (17분쯤, $0.14쯤)
python spine.py approve my_char      # rig/anim_plan.json 확인 뒤: 애니 만들고 영상 뽑기
```

옵션: `--layers-from <폴더>` 는 이미 있는 큐웬 레이어(`layer_0.png ...`)를 써서 클라우드를 건너뜁니다.
`--fill gpt` 는 가려진 곳을 로컬 Z-Image 대신 OpenAI API 로 채우고, `--name` 은 결과 폴더 이름을 정합니다.
계획을 고치고 싶으면 `rig/anim_plan.json` 을 고쳐 `rig/anim_plan_ok.json` 으로 저장한 뒤 `approve` 를 돌립니다.
돈 안 드는 드라이런: `python spine.py plan my_char.png`. 멈춘 실행은 같은 명령으로 이어집니다.

## 웹 화면

```bash
python spine.py web            # http://127.0.0.1:7860/ 을 엽니다. 옵션: --port 7860  --host 127.0.0.1  --no-browser
```

![웹 화면](docs/img/web_ui.png)

한 페이지에서 전부 합니다. 그림을 끌어 놓고(채우기 방식, 원하면 Qwen 레이어 폴더도 고름) **Start** 를 누르면 진행 로그가 실시간으로 보이고,
레이어·파츠·뼈 그림이 나오면 애니 계획을 표(또는 JSON)로 고쳐 **Approve this plan** 으로 승인하고, 애니메이션과 `rig.html` 을 봅니다.
지난 실행을 다시 열어 이어 돌릴 수도 있습니다. 화면 글자는 영어입니다.

- 파이썬 표준 라이브러리만 쓰고 `spine.py` 를 하위 프로세스로 부릅니다(한 번에 한 작업). `127.0.0.1` 에만 열고 `RUNS_DIR` 안의 파일만 내줍니다.
- 새 캐릭터는 클라우드 GPU 를 씁니다(약 17분, $0.14, 시작 전에 화면에 표시). 이미 끝난 단계는 건너뛰므로 끝난 실행을 이어 돌려도 돈이 들지 않습니다.
- 시험(GPU·클라우드 필요 없음): `python tests/test_web_ui.py`

<details><summary>단계별 명령 (<code>spine.py</code> 가 안에서 부르는 것)</summary>

```bash
python qwen_pipeline/qwen_pipeline.py run my_char --src my_char.png --to count   # 그림 읽기(+레이어 수)
python qwen_pipeline/qwen_pipeline.py qwen-batch my_char                          # 클라우드 큐웬 (끝나면 포드 지움)
python qwen_pipeline/qwen_pipeline.py run my_char --to anim                       # 고르기→채우기→검사→시트→뼈→계획
python qwen_pipeline/qwen_pipeline.py run my_char --from anim                     # anim_plan_ok.json 이 있을 때
```
다른 드라이런: `qwen-batch my_char --dry`, `python qwen_pipeline/zfill.py <run> --dry`.
</details>

## 단계

| 단계 | 하는 일 | 출력 | 실패하면 |
|---|---|---|---|
| read | 클로드(`claude -p`)가 그림을 읽음: 큐웬 설명, 몸 설명, 애니 6개(idle·move·attack·skill·hit·death) | `read.json` | 한 번 더 묻고 멈춤 |
| count | (선택) 768px 경계 지도 → 조각 나무 → 큰 덩어리 + 작은 덩어리/2 + 여분 1, 4~12 로 자름 | `bcount/` | `BOUNDARY_MODEL` 없으면 안내하고 멈춤 |
| qwen | Qwen-Image-Layered 4비트, 30단계, 640px. 여러 장을 한 포드에서, pip·모델 받기는 한 번 | `qwen/layer_*.png`, `qwen_sheet.jpg` | 장마다 종료 코드, 포드는 성공·실패 상관없이 지움 + 20분 일 없으면 지킴이가 지움 |
| pick | 클로드가 파츠(2~16개)·이름·입력 레이어·z·담을 것/채울 것, 레이어를 나눠 쓰면 경계 조각 배정 | `pick.json` | 검사 후 다시 물음 |
| fill | `QWEN_FILL=zimage`(기본): 보이는 곳은 원화 그대로, 가려진 곳만 Z-Image. `gpt`: 파츠마다 OpenAI 편집 | `parts/*.png`, `zfill.json` | 로그와 함께 멈춤 |
| check | 빠짐·중복·어긋남·MAE, 원화가 앞뒤를 분명히 보여 주는 곳만 z 순서 고침 | `check.json` | MAE 가 나빠지면 순서 되돌림 |
| sheet | 파츠 시트 + 원화 + 조립 | `parts_assembled.jpg` | – |
| anim | 사람 리거식 리깅(`qwen_rig.py`) → 스파인 기본 JSON → **애니 계획 게이트** | `rig/` | 종료 코드 3 = 계획 승인 대기 |
| render | 리깅 페이지(Playwright)로 프레임 → mp4·시트·틈 수치·애니 포함 스파인 JSON | `*.mp4`, `rig/skeleton_anim.json` | 스파인 내보내기 실패해도 영상은 남음 |
| send | 선택: `SEND_HOOK <파일> <설명>` | `sent.txt` | – |

있는 결과는 건너뛰므로 같은 명령으로 이어 갑니다. `--from <단계>` 는 그 단계부터 다시(이전 결과는 `*.old_<시각>` 으로 옮김).

## 설정

환경 변수 > `config.toml` > 기본값. 전체 목록은 [README.md 의 Settings 표](README.md#settings)와 [`config.example.toml`](config.example.toml).
주요 값: `IMG_PY`(GPU 쪽 파이썬), `FFMPEG`, `RUNS_DIR`, `HF_HOME`, `QP_CLAUDE`(기본 `opus`), `QWEN_FILL`(기본 `zimage`),
`QWEN_LAYERS_AUTO`·`BOUNDARY_MODEL`, `ZFILL_LORA`, `RUNPOD_API_KEY`, `QWEN_ANIM_GATE`(기본 1), `QWEN_RIG`(기본 human).

## 요구 사양

자세한 표는 [REQUIREMENTS.md](REQUIREMENTS.md).

- **OS**: Windows 11 에서 검증. 리눅스는 경로·GPU 잠금이 이식되도록 했지만 시험 안 함.
- **Python**: 3.11 이상 (3.13.5 에서 검증).
- **로컬 GPU**: CUDA 되는 NVIDIA, **VRAM 8GB** 면 됨(RTX 3070 8GB 검증). Z-Image Turbo 4비트 + CPU 오프로드 약 6GB, 경계 모델 약 1GB. 시스템 램 32GB 권장.
- **클라우드 GPU**: 잔액 있는 RunPod 계정, RTX 4090 24GB(보안 클라우드, 시간당 약 $0.89) 에서 Qwen-Image-Layered 4비트.
- **디스크**: Hugging Face 캐시 약 30GB + 실행마다 약 50MB.
- **CLI**: 로그인된 Claude Code(`claude`) — 클로드 구독 또는 API. 선택: `QWEN_FILL=gpt` 용 OpenAI API 키. `ssh`·`tar`, 렌더용 ffmpeg, 크롬 또는 Playwright Chromium.

## 예시: `examples/lantern_bot`

이 저장소용으로 로컬 Z-Image Turbo 로 새로 그린 오리지널 캐릭터. 같은 원화·같은 큐웬 레이어 11장(클라우드는 한 번만)·같은 파츠 목록
(`pick.json`)으로 채우기만 바꿔 두 번 돌렸습니다: `QWEN_FILL=zimage`(로컬, 무료), `QWEN_FILL=gpt`(OpenAI 이미지 편집, 낮은 화질). LoRA 없음.
파일: [`examples/lantern_bot/zimage`](examples/lantern_bot/zimage), [`examples/lantern_bot/gpt`](examples/lantern_bot/gpt).

![Z-Image 채우기 vs GPT 채우기](examples/lantern_bot/compare_zimage_vs_gpt.jpg)

| 수치 | Z-Image 채우기 | GPT 채우기 |
|---|---|---|
| 큐웬 레이어 (경계 모델) | 11장 (실루엣·덩어리 2장 뺌) | 같은 레이어 |
| 파츠 | 10개 | 11개 (검사 단계가 `strap_plate` 추가) |
| 빠짐 | 0.00% | 0.34% |
| 진짜 중복 (검사 뒤 남은 것) | 0쌍 (작은 겹침 9쌍) | 0쌍 (작은 겹침 5쌍) |
| 색 어긋남 | 1.66% | 3.08% |
| 조립 MAE | 0.0 (보이는 픽셀은 원화 그대로) | 9.4 (파츠를 다시 그림) |
| 파츠 속 가려진 넓이 (파츠 픽셀 합 − 조립 실루엣) | 299,126px | 204,888px |
| 채움 모델이 새로 그린 넓이 | 4,250px, 파츠 3개 | 파츠 통째로 다시 그림 (676,748px) |
| 뼈 | 26개 | 28개 |
| 시간: 채우기 + 검사 | 4.2분 (모델 불러오기 약 3분 포함, 로컬 RTX 3070) | 2.7분 (GPT 36초, 클로드 검토 + 다시 받기 4번 128초) |
| 비용 | $0 (공통 큐웬 클라우드 $0.14) | **$0.61** (GPT 14번) + 같은 $0.14 |

그림으로 본 차이:

- Z-Image 는 원화를 그대로 유지하지만(MAE 0) 큐웬이 남긴 것이 파츠에 그대로 남습니다. `뒷팔` 에는 헬멧 유령, `머리` 눈 자리엔 청록 덩어리,
  `배낭` 엔 어두운 얼룩이 있고, 가려진 곳은 거의 채우지 않아(4,250px) `몸통` 은 잘린 모양입니다.
- GPT 는 파츠가 더 깨끗하고 완전합니다(온전한 달걀 몸통, 민무늬 헬멧, `뒷팔` 의 헬멧 유령 없음). 대신 다시 그려서 윤곽·스카프·어깨끈 크기가 조금 바뀌고
  MAE 9.4, 작은 빈틈(빠짐 0.34%)이 생겨 조립 모습이 원화와 눈에 띄게 다릅니다.
- 그래서 쉬는 자세가 원화와 같아야 하고 파츠가 쓸 만하면 되는 경우는 Z-Image, 파츠를 떼어 움직일 때의 완성도가 중요하고 약간의 변형과 소액 API 비용을
  받아들이면 GPT 가 낫습니다. 캐릭터 한 명을 한 번씩 돌린 결과라 벤치마크는 아닙니다.

## 예시: `examples/wrench_wanderer`

두 번째 오리지널 캐릭터(사람형, 후드 망토와 큰 렌치 지팡이)입니다. 로컬 Z-Image Turbo 로 그리고 기본 설정으로 한 번 돌렸습니다.
애니메이션 계획에서 **승인 대기** 중이라 애니 키·GIF 는 아직 없습니다.

| 원화 | 파츠 조립 | 뼈 |
|---|---|---|
| <img src="examples/wrench_wanderer/source.png" height="300"> | <img src="examples/wrench_wanderer/parts_assembled.jpg" height="300"> | <img src="examples/wrench_wanderer/rig_bones.png" height="300"> |

파츠 9개 · 큐웬 레이어 12 · 빠짐 0.00 % · 진짜 중복 1쌍 · 어긋남 2.43 % · 조립 MAE 0.0 · 뼈 27개 · 계획까지 약 19분 · $0.18.
파일은 [`examples/wrench_wanderer`](examples/wrench_wanderer).

## 예시: `examples/thornback`

사람이 아닌 예시입니다. 직접 만든 네발 몬스터(옆모습, 굽은 뿔 둘, 등 골판, 긴 꼬리)를 로컬 Z-Image Turbo 로 그려 한 번 돌렸습니다
(`python spine.py thornback.png --name thornback --qwen cloud`, 큐웬 12레이어). 애니 계획에서 멈췄고 **승인 대기**입니다(애니 키·GIF 없음).

| 원화 | 파츠 조립 | 뼈 |
|---|---|---|
| <img src="examples/thornback/source.png" height="200"> | <img src="examples/thornback/zimage/parts_assembled.jpg" height="200"> | <img src="examples/thornback/zimage/rig_bones.png" height="200"> |

파츠 6개(다리는 조각 6개) · 빠짐 0.00 % · 조립 MAE 0.08 · 뼈 28개(다리 사슬 6 + IK) · $0.13 · 애니: 계획 승인 대기.
한계: 다리가 뼈·조각으로는 나뉘었지만 다리마다 깨끗한 파츠 하나는 아닙니다(큐웬이 앞다리 쌍·뒷다리 쌍을 섞어 줌). 머리·꼬리는 `body` 안에 남습니다.
자세한 것은 [`examples/thornback`](examples/thornback).
## 알려진 한계

- 큐웬 레이어는 640px 로 만들어 원화 크기로 키우므로 가장자리가 0.5% 안팎 어긋날 수 있습니다.
- 중복 수치는 '같은 자리 같은 색'이라 나무 뒤 나무처럼 제대로 채운 곳도 잡힙니다. 0.5 미만은 눈으로 판단합니다.
- Z-Image 채우기는 작은 부스러기를 남길 수 있어 떨어진 섬은 지우지만, 채운 곳의 그림체가 원화와 조금 다를 수 있습니다.
- count 단계의 경계 모델 가중치는 배포하지 않습니다. 없으면 레이어 수를 고정(8)하거나 jobs.json 의 `layers` 로 정하세요.
- 애니는 파츠 회전·이동·크기·투명도와 메시 휘기뿐이고 새 이펙트 그림은 없습니다.
- 애니 계획은 사람이 승인해야 키를 만듭니다(의도된 설계).
- 그림 한 장에 클로드 호출 약 3~6번(읽기, 고르기, 뼈 + 뼈 확인, 이후 애니).

## 비용·시간 (예시 실측, 2026-12-03)

| 단계 | 시간 | 비용 |
|---|---|---|
| read (클로드) | 17초 | 구독 |
| count (경계 모델, RTX 3070) | 10초 | – |
| qwen 11레이어 (RunPod 4090 보안, 포드 띄우기·pip·모델 받기 포함) | 10분 (큐웬 자체 5.3분) | **$0.14** |
| pick (클로드) | 92초 | 구독 |
| 채우기 (Z-Image Turbo, RTX 3070, 모델 불러오기 약 3분 포함) | 4.2분 | – |
| 검사 + 시트 | 6초 | – |
| 리깅: 뼈 + 뼈 확인(클로드 2번), 관절 캡, 그림자, 스파인 기본 JSON | 72초 | 구독 |
| **애니 계획까지 합계** | **약 17분** | **$0.14** + 클로드 4번 |

`QWEN_FILL=gpt` 면 GPT 한 번(낮은 화질, 1024px)당 약 $0.04 가 더 듭니다. 예시는 14번 = $0.61 이고 포드 시간은 늘지 않습니다.

`qwen-batch` 로 여러 장을 한 포드에서 돌리면 준비(약 5분)는 한 번, 장당 약 5분입니다.

## 라이선스

코드와 예시: [Apache-2.0](LICENSE). 모델·API·스파인은 각자 조건이 있습니다 → [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
**결과를 스파인 에디터로 열려면 스파인 에디터 라이선스가 따로 필요합니다.**
