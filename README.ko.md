# PeelRig

<p align="center"><img src="docs/img/hero.gif" width="600" alt="lantern_bot 애니메이션 6개: idle, move, attack, skill, hit, death"></p>

**2D 캐릭터 그림 한 장**을 **스파인식 파츠와 뼈대**로 바꾸는 파이프라인입니다.
Qwen-Image-Layered 가 그림을 레이어로 나누고, 클로드가 파츠를 고르고 이름을 붙이며, 한 파츠에 여러 몸 부위(머리+몸통+꼬리, 섞인 다리)가
붙어 있으면 부위마다 한 파츠로 자르고, Z-Image Turbo 가 가려진 곳을 채우고,
클로드가 뼈를 심습니다(팔다리 3뼈·IK·physics·늘어나는 메시). 애니메이션은 계획을 사람이 승인한 뒤에만 만듭니다.

[English README](README.md)

**[브라우저에서 바로 보기](https://jaewonjung6446.github.io/peelrig/)** (설치 없이 리깅·애니메이션 페이지 체험) · 내 그림은 로컬 [웹 화면](#웹-화면)으로

| 원화 | 큐웬 레이어 | 뼈 |
|---|---|---|
| <img src="examples/lantern_bot/source.png" height="300"> | <img src="examples/lantern_bot/qwen_sheet.jpg" height="300"> | <img src="examples/lantern_bot/zimage/rig_bones.png" height="300"> |

참고: 이 lantern_bot 실행에서는 애니 포함 스파인 4.2 JSON 내보내기가 실패했습니다(페이지 요소 하나가 없어서, 12-03 고침). 애니별 틈 수치는 `examples/lantern_bot/zimage/anims/render_stats.json`.

## 흐름

```mermaid
flowchart LR
    subgraph S1["1 · 레이어"]
        direction TB
        SRC["source.png"] --> READ["<b>read</b> · 클로드<br/>큐웬용 설명, 몸 설명,<br/>애니 6개 제안"]
        READ --> COUNT["<b>count</b> · 선택<br/>레이어 수 4~12"]
        COUNT --> QWEN["<b>qwen</b> · 내 GPU 또는 RunPod<br/>Qwen-Image-Layered<br/>→ RGBA 레이어 N장"]
    end
    subgraph S2["2 · 파츠"]
        direction TB
        PICK["<b>pick</b> · 클로드<br/>레이어 → 파츠 이름,<br/>앞뒤 순서"] --> SPLIT["<b>split</b> · 클로드<br/>몸 부위마다 한 파츠:<br/>머리·꼬리·다리 하나씩"]
        SPLIT --> FILL["<b>fill</b> · 로컬 GPU<br/>원화 픽셀 +<br/>Z-Image 인페인트"]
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
| 2 · 파츠 | `pick.json`, `split/`, `parts/*.png`, `zfill.json`, `check.json`, `parts_assembled.jpg` |
| 3 · 리깅과 애니 | `rig/rig_bones.png`, `rig/spine/skeleton.json`, `rig/anim_plan.json` → 승인 뒤 `*.mp4`, `rig/skeleton_anim.json` |

## 빠른 시작

```bash
git clone <저장소> && cd peelrig
python -m venv .venv && .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m playwright install chromium                     # 또는 설치된 크롬 사용(playwright_channel = "chrome")
copy config.example.toml config.toml                      # 필요하면 경로 수정
set RUNPOD_API_KEY=...                                    # 선택: 내 그래픽카드가 큐웬에 모자랄 때만 (아래 참고)
claude --version                                          # 로그인된 Claude Code CLI (구독 또는 API 키)

python spine.py my_char.png          # 그림 → 파츠 → 뼈, 애니 계획에서 멈춤 (17분쯤, $0.14쯤)
python spine.py approve my_char      # rig/anim_plan.json 확인 뒤: 애니 만들고 영상 뽑기
```

옵션: `--layers-from <폴더>` 는 이미 있는 큐웬 레이어(`layer_0.png ...`)를 써서 클라우드를 건너뜁니다.
`--fill gpt` 는 가려진 곳을 로컬 Z-Image 대신 OpenAI API 로 채우고, `--name` 은 결과 폴더 이름을 정합니다.
계획을 고치고 싶으면 `rig/anim_plan.json` 을 고쳐 `rig/anim_plan_ok.json` 으로 저장한 뒤 `approve` 를 돌립니다.
돈 안 드는 드라이런: `python spine.py plan my_char.png`. 멈춘 실행은 같은 명령으로 이어집니다.

큐웬 실행 위치: `--qwen auto`(기본)는 내 그래픽카드 VRAM 이 16GB 이상이면 내 PC 에서, 모자라면 RunPod(`RUNPOD_API_KEY` 가 있을 때만)에서 돌립니다.
`--qwen local`·`--qwen cloud` 로 정할 수도 있습니다. **RunPod 는 선택 사항입니다.**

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
python qwen_pipeline/qwen_pipeline.py run my_char --to anim                       # 고르기→의미 자르기→채우기→검사→시트→뼈→계획
python qwen_pipeline/qwen_pipeline.py run my_char --from split --to anim          # 의미 자르기(와 그 뒤)만 다시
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
| pick | 클로드가 파츠(2~16개)·이름·입력 레이어·z·담을 것/채울 것, **딱딱한 파츠**(무기·도구·지팡이) 표시, 레이어를 나눠 쓰면 경계 조각 배정. 애니에 꼭 필요한데 원화에 아예 안 보이는 부위(몸 뒤에 가려진 반대쪽 팔, 뒤로 돌린 손, 벌린 입, 망토 안감)가 있을 때만 **추가 파츠**를 최대 3개 선언(대부분 0개): 설명·닮게 그릴 보이는 파츠(좌우 반전 가능)·자리·z | `pick.json` | 검사 후 다시 물음 |
| split | 큐웬은 몸 부위가 아니라 색·앞뒤 깊이로 나누므로, 고른 파츠 하나에 머리+몸통+꼬리가 붙거나 다리 하나가 두 파츠에 나뉠 수 있음. 클로드가 파츠마다 떨어진 섬에 번호를 붙인 좌표 격자 그림을 보고, 따로 움직일 부위가 붙어 있을 때만 새 파츠 이름과 씨앗(섬 번호·점, `bcount/pieces.npy` 가 있으면 경계 조각)·이어진 살(목·꼬리 뿌리)을 가를 선을 정함. 자르기는 CPU(선 + 원화 색 위 마커 워터셰드, **경계 모델 없어도 됨**), 클로드가 결과를 한 번 확인. 같은 이름이면 합침. 이음매 뒤쪽 부위는 채우기용 띠를 받고, 이음매 가운데는 뼈 관절 힌트가 됨. 자를 것 없다고 하면 아무것도 안 바꿈 | `split/`, `pick.json` (`pick_nosplit.json` = 자르기 전) | 거의 빈 새 파츠는 이웃에 다시 붙이고 확인 때 클로드에 알림 |
| fill | `QWEN_FILL=zimage`(기본): 보이는 곳은 원화 그대로, 가려진 곳만 Z-Image. `gpt`: 파츠마다 OpenAI 편집. 추가 파츠는 늘 로컬로: 참고 파츠를 (반전해) 자리에 맞춰 놓고 그 모양 안을 Z-Image 로 다시 그림(strength 0.65, 색·선은 원화에서), 참고가 없으면 처음부터. split 단계로 나뉜 파츠는 이음매 뒤쪽 띠(머리 밑 목, 꼬리 뿌리 밑 엉덩이)도 칠함: Z-Image 로, Z-Image 가 비워 두면 그 파츠 자기 색으로 | `parts/*.png`, `zfill.json`, `parts/<추가>_extra/` | 로그와 함께 멈춤 |
| check | 빠짐·중복·어긋남·MAE, 원화가 앞뒤를 분명히 보여 주는 곳만 z 순서 고침. 추가 파츠는 이 수치에서 빼고 `extra` 로 따로 셈(크기·쉬는 자세에서 보이는 픽셀·원화 밖 픽셀), 시트에 주황 테두리 | `check.json` | MAE 가 나빠지면 순서 되돌림 |
| sheet | 파츠 시트 + 원화 + 조립 | `parts_assembled.jpg` | – |
| anim | 사람 리거식 리깅(`qwen_rig.py`), 딱딱한 파츠는 한 뼈(사슬·메시 섞기 없음, 쥔 손 뼈의 자식), split 단계가 짐승 몸 구조라 하면 몸 구조 뼈 규칙(몸통 사슬, 자른 이음매에 축), 몸 `tail` 은 키 받는 뿌리 뼈(마디만 physics) → 스파인 기본 JSON → **애니 계획 게이트** | `rig/` | 종료 코드 3 = 계획 승인 대기 |
| render | 틈 메우기(메시가 실제로 벌어지는 곳만 파츠를 가려진 쪽으로 늘림) → 리깅 페이지(Playwright)로 프레임 → mp4·시트·틈 수치(페이드 무시)·애니 포함 스파인 JSON | `*.mp4`, `rig/skeleton_anim.json` | 스파인 내보내기 실패해도 영상은 남음 |
| send | 선택: `SEND_HOOK <파일> <설명>` | `sent.txt` | – |

**파츠 움직임 방식(회전 / 휨).** 애니를 요청하기 전에 클로드가 원화와 파츠 그림을 보고 파츠마다 `rigid`(껍데기·갑옷·돌·쇠·나무·무기·뿔·집게·
딱딱한 다리 마디: 통째로 돌리고 관절은 겹침으로 가림) 또는 `bend`(살·천·머리카락·깃털·꼬리·줄기·액체: 메시를 휘고, 사슬 마디가 차례로 늦게 따라가고,
덩어리는 눌렸다 늘어남)를 정합니다. 이 목록은 애니 요청 글과 `anim_plan.json` 에 들어가 계획을 승인할 때 보입니다(`qwen_pipeline/part_mode.py`,
결과 `rig/part_mode.json`, 파츠 그림이 같으면 다시 묻지 않음). 딱딱한·말랑한 파츠가 섞인 시험 캐릭터 하나에서 같은 승인 계획으로 두 번씩 잰 평균 틈: 없을 때 5.0‰, 있을 때 3.6‰.
`QWEN_PART_MODE_MESH=1` 이면 rigid 파츠 메시를 한 뼈 100% 로도 묶습니다. 딱딱한 파츠가 덜 휘지만(강체로 안 맞는 정도 약 절반) IK 발이 더 미끄러져
(발 고정 0.55 → 0.35) 기본은 끔입니다.

있는 결과는 건너뛰므로 같은 명령으로 이어 갑니다. `--from <단계>` 는 그 단계부터 다시(이전 결과는 `*.old_<시각>` 으로 옮김).

## 설정

환경 변수 > `config.toml` > 기본값. 전체 목록은 [README.md 의 Settings 표](README.md#settings)와 [`config.example.toml`](config.example.toml).
주요 값: `IMG_PY`(GPU 쪽 파이썬), `FFMPEG`, `RUNS_DIR`, `HF_HOME`, `QP_CLAUDE`(기본 `opus`), `QWEN_FILL`(기본 `zimage`),
`QWEN_LAYERS_AUTO`·`BOUNDARY_MODEL`, `ZFILL_LORA`, `QWEN_RUNNER`(기본 auto: local·cloud), `QWEN_LOCAL_MIN_VRAM`(기본 16), `QWEN_LOCAL_OFFLOAD`(기본 auto), `RUNPOD_API_KEY`(선택), `QWEN_ANIM_GATE`(기본 1), `QWEN_RIG`(기본 human).

| 변수 | 기본값 | 뜻 |
|---|---|---|
| `QWEN_EXTRA_PARTS` | `1` | `0` = 추가 파츠(원화에 없는 부위)를 묻지도 그리지도 않음 |
| `QWEN_EXTRA_STRENGTH` | `0.65` | 추가 파츠를 그릴 때 참고 파츠(반전·복사)를 Z-Image 가 얼마나 다시 그릴지 (1 = 처음부터) |
| `QWEN_SEMANTIC_SPLIT` | `1` | `0` = split 단계 끔(파츠 = 고른 큐웬 레이어 묶음 그대로). 켜져 있어도 클로드가 자를 것 없다고 하면 그대로 |
| `QWEN_SPLIT_REVIEW` | `1` | `0` = 자른 뒤 확인 호출 한 번 건너뜀 |
| `QWEN_SPLIT_UNDERLAP` | `0.18` | 이음매 뒤쪽에 채울 띠 깊이, × √(작은 쪽 파츠 넓이), 10~64 px |
| `QWEN_RIGID_PROPS` | `1` | `0` = 딱딱한 소품 표시 끔 (무기·도구가 예전처럼 메시로 휨) |
| `QWEN_PART_MODE` | `1` | `0` = 파츠 움직임 방식 끔 (애니 요청에 어느 파츠를 돌리고 휠지 안 알림) |
| `QWEN_PART_MODE_MESH` | `0` | `1` = rigid 파츠 메시를 한 뼈 100% 로 (이웃은 계속 따라감), IK 발이 미끄러질 수 있음 |
| `PART_MODE_MODEL` | `QP_CLAUDE` | 파츠 방식 판단에 쓰는 클로드 모델 |
| `SPINE_SEAM_MESH` / `SPINE_SEAM_GROW_MAX` / `SPINE_SEAM_STEP` | `1` / `16` / `2` | 틈 메우기를 리깅 페이지와 같은 메시 변형으로 잼(`0` = 예전 통째 추정), 늘린 곳은 원래 윤곽에서 이 px 안만, n 프레임마다 잼 |
| `SPINE_MESH_FIELD_BASE` | `1` | 관절 섞기 마당을 늘리기 전 원래 파츠 모양으로 |
| `SPINE_FLASH_MAX` | `0.45` | 피격 번쩍임(슬롯 flash) 최대 세기 |

## 요구 사양

자세한 표는 [REQUIREMENTS.md](REQUIREMENTS.md).

- **OS**: Windows 11 에서 검증. 리눅스는 경로·GPU 잠금이 이식되도록 했지만 시험 안 함.
- **Python**: 3.11 이상 (3.13.5 에서 검증).
- **로컬 GPU**: CUDA 되는 NVIDIA. 큐웬 말고는 **VRAM 8GB** 면 됨(RTX 3070 8GB 검증). Z-Image Turbo 4비트 + CPU 오프로드 약 6GB, 경계 모델 약 1GB. 시스템 램 32GB 권장.
- **Qwen-Image-Layered** (셋 중 하나):
  - **내 그래픽카드, VRAM 16GB 이상** (24GB 면 오프로드 없이) — 무료. 클라우드에서 돌리는 것과 같은 4비트 스크립트이지만, 내 PC 경로는 새로 넣어서 16·24GB 카드에서 시간은 아직 재지 않았습니다(예시는 클라우드로 만듦).
  - **RunPod (선택)** — 잔액 있는 계정, RTX 4090 24GB 보안 클라우드, 시간당 약 $0.89 (캐릭터당 $0.14).
  - **둘 다 없으면** — 다른 도구로 만든 레이어(`layer_0.png ...`)를 `--layers-from` 으로.
- **디스크**: Hugging Face 캐시 약 30GB + 실행마다 약 50MB.
- **CLI**: 로그인된 Claude Code(`claude`) — 클로드 구독 또는 API. 선택: `QWEN_FILL=gpt` 용 OpenAI API 키. `ssh`·`tar`(RunPod 쓸 때만), 렌더용 ffmpeg, 크롬 또는 Playwright Chromium.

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
- 두 번째 사례(2026-12-08, 공개할 수 없는 게임 몬스터): 버섯 열 개쯤이 겹쳐 덮은 나무 그루터기. 큐웬 레이어가 구멍투성이였고, Z-Image 채우기로는
  `몸통` 의 가려진 윗면이 뚫린 채 남고, 먼 팔에 버섯·몸통 가장자리 조각이 붙고, 버섯 갓 파츠에 엉뚱한 윤곽선 호가 남았습니다. 같은 레이어·같은 `pick.json` 으로
  GPT 채우기(12번, $0.52)를 하니 모든 파츠가 온전하고 깨끗했습니다(파츠 시트를 눈으로 판정). 여러 물체가 본체를 덮는 그림은 `QWEN_FILL=gpt` 를 쓰세요.

## 예시: `examples/thornback`

사람이 아닌 예시입니다. 직접 만든 네발 몬스터(옆모습, 굽은 뿔 둘, 등 골판, 긴 꼬리)를 로컬 Z-Image Turbo 로 그렸고, 큐웬 12레이어는
RunPod 한 번($0.13)으로 만들었습니다. 큐웬이 머리+몸통+꼬리를 한 레이어에, 네 다리를 네 레이어에 섞어 줘서 첫 번(고르기만)은 머리·꼬리가
`body` 안에 있고 다리 조각 6개가 겹쳤습니다. 같은 레이어로 **split** 단계를 돌렸더니(`--from pick`, 클라우드 비용 없음) 클로드가 목과
꼬리 뿌리를 자르고, 다리 조각을 다리마다 한 파츠로 모으고, 두 레이어에 나뉜 다리를 합쳤습니다. 애니 계획을 승인한 뒤 클로드가 애니 6개를 만들었습니다(약 7분, `--from anim`).

| idle | move | attack |
|---|---|---|
| ![](examples/thornback/anims/idle.gif) | ![](examples/thornback/anims/move.gif) | ![](examples/thornback/anims/attack.gif) |
| **skill** | **hit** | **death** |
| ![](examples/thornback/anims/skill.gif) | ![](examples/thornback/anims/hit.gif) | ![](examples/thornback/anims/death.gif) |

애니별 최대 틈(몸 넓이 대비 ‰): idle 1.15, move 5.86, attack 1.59, skill 3.00, hit 1.34, death 3.89
(`examples/thornback/anims/render_stats.json`). 애니가 든 Spine 4.2 JSON: `examples/thornback/anims/skeleton_anim.json`.

![자르기 전후](examples/thornback/compare_split.jpg)

| | 파츠 | 머리 / 꼬리 / 네 다리 따로 | 빠짐 | 조립 MAE | 진짜 중복 | 뼈 |
|---|---|---|---|---|---|---|
| 전 (고르기만) | 6 | 아니오 / 아니오 / 아니오 (다리 조각 6) | 0.00 % | 0.08 | 1쌍 (40,386 px) | 27 + root |
| **후 (고르기 + 자르기)** | **8** | **예 / 예 / 예** | 0.00 % | 0.02 | 0 | 26 + root (꼬리 뿌리 키, 다리 3뼈 + IK) |

자르기에 경계 모델은 쓰지 않았습니다. 머리 밑 목과 꼬리 뿌리 밑 엉덩이는 이음매 띠로 칠해 둡니다. 아직 거친 곳: 원화의 3.1 %(꼬리
아랫면, 버린 잔상 레이어에만 있음)는 가장 가까운 파츠로 가고, 이음매 띠는 그린 명암이 아니라 자기 색으로 고르게 칠한 것입니다. 자세한 것·자른 그림·애니 계획은 [`examples/thornback`](examples/thornback).

## 비슷한 프로젝트와 비교

그림 한 장에서 스파인 리깅까지 가는 공개 프로젝트 (2026-12-03 확인, 별 수는 GitHub 기준):

| | **PeelRig** (이것) | [OCS](https://github.com/sleeeppy/OCS) | [spine-animation-ai](https://github.com/GenielabsOpenSource/spine-animation-ai) | [See-through](https://github.com/shitagaki-lab/see-through) |
|---|---|---|---|---|
| 입력 | 그림 한 장 | 그림 한 장 | 나눠진 파츠 PNG (또는 Gemini 로 나누기) | 애니 그림 한 장 |
| 되는 대상 | **아무거나**: 로봇·몬스터·동물·소품 (그림마다 클로드가 파츠 이름을 정함) | 애니풍 사람 (See-through 사용) | 이미 파츠로 나눈 것 | **애니풍 사람** (몸 부위 태그 23개 고정, Live2D 모델로 학습) |
| 레이어 나누기 | Qwen-Image-Layered + 클로드가 파츠 고르기·이름 | See-through | Gemini 스프라이트 시트 + 연결 성분 | 자체 모델 (SIGGRAPH 2026) |
| 가려진 곳 | **채움** (Z-Image 인페인트 또는 GPT) | 안 채움 | 안 채움 | 일부 (2.5D 레이어) |
| 뼈 | 클로드가 배치, 팔다리 3뼈·IK·physics | 사람이 관절을 끌어 놓음 | SIFT/RANSAC 위치 + JSON | – (레이어만) |
| 애니 | 6개 (idle·move·attack·skill·hit·death), **사람이 계획 승인 뒤** | 프리셋 (idle·walk·wave·jump·turn_head) | 클로드가 키 작성 (idle·walk·run·attack 등) | – |
| 결과 | 스파인 4.2 JSON, mp4·gif, 리깅 웹 페이지 | 스파인 4.2 JSON + 아틀라스 + HTML 미리보기 | 스파인 4.2 JSON + 아틀라스 + HTML 미리보기 | PSD 레이어 |
| 품질 수치 | 실행마다 빠짐·중복·색 어긋남·MAE | – | – | 논문 지표 |
| GPU | 8GB + 큐웬은 내 PC 16GB 또는 RunPod | 8~16GB(오프로드) 또는 애플 실리콘 | 없음 (API) | GPU |
| 필요한 것 | Claude Code CLI | – | 클로드 (나누기는 Gemini) | – |
| 라이선스 | **Apache-2.0** | Apache-2.0 | PolyForm **비상업** | Apache-2.0 |
| 별 | 새로 공개 | 5 | 867 | 6,026 |

이 프로젝트가 다른 점: 사람 몸 구조에 묶여 있지 않습니다(Qwen-Image-Layered 는 범용 레이어 모델이고 파츠 목록을 그림마다 정해서 게임 몬스터·소품도 됨). 다른 파츠 뒤에 가려진 곳을 채워 파츠를 떼어 움직일 수 있고, 실행마다 수치를 남기고, 애니 키는 사람이 승인한 계획으로만 만듭니다.
다른 프로젝트가 앞선 점: OCS 는 브라우저에서 뼈를 손으로 고칠 수 있고 애플 실리콘에서도 돕니다. spine-animation-ai 는 로컬 GPU 가 필요 없고 스킨 바꾸기 도구가 있습니다. See-through 는 학회 심사를 거친 레이어 모델입니다.
같은 그림으로 나란히 돌려 본 것은 아니어서, 이 표는 기능 비교이고 품질 비교가 아닙니다.

## 알려진 한계

- 큐웬 레이어는 640px 로 만들어 원화 크기로 키우므로 가장자리가 0.5% 안팎 어긋날 수 있습니다.
- 중복 수치는 '같은 자리 같은 색'이라 나무 뒤 나무처럼 제대로 채운 곳도 잡힙니다. 0.5 미만은 눈으로 판단합니다.
- Z-Image 채우기는 작은 부스러기를 남길 수 있어 떨어진 섬은 지우지만, 채운 곳의 그림체가 원화와 조금 다를 수 있습니다.
- count 단계의 경계 모델 가중치는 배포하지 않습니다. 없으면 레이어 수를 고정(8)하거나 jobs.json 의 `layers` 로 정하세요.
- 애니는 파츠 회전·이동·크기·투명도와 메시 휘기뿐이고 새 이펙트 그림은 없습니다.
- 추가 파츠(원화에 없는 부위를 새로 그린 것)는 참고 모양을 많이 따라가고(기본 세기에선 반전한 주먹은 주먹으로 남음), 참고 없이 그린 파츠는
  뜻한 조각과 다를 수 있습니다. `parts_assembled.jpg` 로 확인하세요.
- 망토 끝과 움직이는 다리 사이처럼 가는 틈은 아직 생길 수 있습니다(틈 메우기는 윤곽에서 16 px 안만 늘림).
- 애니 계획은 사람이 승인해야 키를 만듭니다(의도된 설계).
- split 단계의 자르는 선은 클로드가 격자에서 읽은 좌표라 목·꼬리 뿌리에서 몇 px 어긋날 수 있고, 경계 모델이 없으면 이어진 조각 안의
  경계는 배운 경계가 아니라 원화 색 경계(워터셰드)를 따릅니다. 클로드가 한 번 확인하지만 `split/result_*.png` 로 확인하세요.
- 그림 한 장에 클로드 호출 약 5~8번(읽기, 고르기, 자르기 + 자르기 확인, 뼈 + 뼈 확인, 이후 애니).

## 비용·시간 (예시 실측, 2026-12-03)

| 단계 | 시간 | 비용 |
|---|---|---|
| read (클로드) | 17초 | 구독 |
| count (경계 모델, RTX 3070) | 10초 | – |
| qwen 11레이어 (RunPod 4090 보안, 포드 띄우기·pip·모델 받기 포함) | 10분 (큐웬 자체 5.3분) | **$0.14** (내 16GB 이상 그래픽카드면 무료, 시간 미측정) |
| pick (클로드) | 92초 | 구독 |
| split + 자르기 확인 (클로드 2번, thornback) | 71초 | 구독 |
| 채우기 (Z-Image Turbo, RTX 3070, 모델 불러오기 약 3분 포함) | 4.2분 | – |
| 검사 + 시트 | 6초 | – |
| 리깅: 뼈 + 뼈 확인(클로드 2번), 관절 캡, 그림자, 스파인 기본 JSON | 72초 | 구독 |
| **애니 계획까지 합계** | **약 17분** (split 약 1분 더) | **$0.14** + 클로드 4번 (split 있으면 6번) |

`QWEN_FILL=gpt` 면 GPT 한 번(낮은 화질, 1024px)당 약 $0.04 가 더 듭니다. 예시는 14번 = $0.61 이고 포드 시간은 늘지 않습니다.

`qwen-batch` 로 여러 장을 한 포드에서 돌리면 준비(약 5분)는 한 번, 장당 약 5분입니다.

## 라이선스

코드와 예시: [Apache-2.0](LICENSE). 모델·API·스파인은 각자 조건이 있습니다 → [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
**결과를 스파인 에디터로 열려면 스파인 에디터 라이선스가 따로 필요합니다.**
