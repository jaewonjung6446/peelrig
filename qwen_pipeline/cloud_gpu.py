"""RunPod cloud GPU helper (used by `qwen_pipeline.py qwen-batch`).

API key: environment variable RUNPOD_API_KEY, or one line in the file RUNPOD_KEY_FILE (default ~/.runpod_key). Never commit it.
SSH key: RUNPOD_SSH_KEY (default ~/.ssh/id_ed25519, its .pub is sent to the pod).
  python cloud_gpu.py key <API키>         열쇠 저장 + 잔액 확인
  python cloud_gpu.py up [--gpu 4090] [--hours 3] [--secure] [--spot] [--disk 30]
                                           --gpu 3090·4090·5090·a4000·a5000·a6000·a100·h100 (쉼표로 여러 개 = 앞에서부터 빈 것)
                                           --spot 스팟(중단 가능, 보통 절반쯤 값) — 중간 저장하는 일에만
                                           포드 띄우고 SSH 될 때까지 기다림, --hours 지나면 포드가 스스로 멈춤
  python cloud_gpu.py test                 nvidia-smi·torch 확인
  python cloud_gpu.py push <로컬 폴더> [원격 경로]   폴더 올리기 (기본 /workspace/<폴더 이름>)
  python cloud_gpu.py run "명령"           원격에서 명령 (/workspace 에서)
  python cloud_gpu.py pull <원격 경로> <로컬 폴더>  결과 받기
  python cloud_gpu.py ssh                  SSH 접속 명령 출력
  python cloud_gpu.py status               포드·요금 상태
  python cloud_gpu.py down                 포드 지우기 (요금 끝, /workspace 도 지워짐)
  python cloud_gpu.py guard [포드 ID]      자동 정리 지킴이 (up 이 알아서 띄움, 꺼졌을 때 다시 띄우기용)

실험 끝나면 자동 정리:
  GPU 계산·python·tar·pip 이 하나도 없이 IDLE_MIN 분 지나면 PC 쪽 지킴이가 /workspace 를
  ~/runpod_results/<포드>_<시각> 로 받고(200MB 넘는 파일 빼고) 포드를 지운다.
  PC 가 꺼져 있어 지킴이가 못 하면 포드가 REMOTE_IDLE_MIN 분 뒤 스스로 멈춘다(GPU 요금 끝, 볼륨은 남음).
  계속 붙잡아 두려면 원격에 /workspace/.keep 파일을 만든다.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

# 11-17: rest.runpod.io/v1 이 없어짐(DNS 없음) → REST v2. 몸통 모양·상태 이름이 바뀜 (예전 판 cloud_gpu.before_v2_1117.py)
API = "https://api.runpod.io/v2"
GQL = "https://api.runpod.io/graphql"
KEY_FILE = Path(os.path.expanduser(os.environ.get("RUNPOD_KEY_FILE", "~/.runpod_key")))
STATE_FILE = Path.home() / ".runpod_pod.json"
SSH_KEY = Path(os.path.expanduser(os.environ.get("RUNPOD_SSH_KEY", "~/.ssh/id_ed25519")))
IMAGE = "runpod/pytorch:1.6.0-cu1281-torch2130-ubuntu2204"
GUARD_LOG = Path.home() / ".runpod_guard.log"
IDLE_MIN, REMOTE_IDLE_MIN = 20, 40
BUSY_SH = ('if [ -e /workspace/.keep ] || [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] '
           '|| ps -eo args | grep -v -E "jupyter|grep|idle_guard|sshd" | grep -q -E "python|tar |pip|wget|curl|rsync"; '
           'then echo busy; else echo idle; fi')
REMOTE_GUARD = f"""#!/bin/bash
i=0
while sleep 60; do
  s=$({BUSY_SH})
  if [ "$s" = busy ]; then i=0; else i=$((i+1)); fi
  if [ $i -ge {REMOTE_IDLE_MIN} ]; then runpodctl stop pod $RUNPOD_POD_ID; i=0; fi
done
"""
GPUS = {
    "3090": "NVIDIA GeForce RTX 3090",
    "4090": "NVIDIA GeForce RTX 4090",
    "5090": "NVIDIA GeForce RTX 5090",
    "a5000": "NVIDIA RTX A5000",
    "a4000": "NVIDIA RTX A4000",
    "a6000": "NVIDIA RTX A6000",
    "a40": "NVIDIA A40",
    "l40s": "NVIDIA L40S",
    "a100": "NVIDIA A100 80GB PCIe",
    "h100": "NVIDIA H100 80GB HBM3",
}


def key():
    if os.environ.get("RUNPOD_API_KEY"):
        return os.environ["RUNPOD_API_KEY"].strip()
    if not KEY_FILE.exists():
        sys.exit("실패: RunPod API 키가 없어요. python cloud_gpu.py key <API키>")
    return KEY_FILE.read_text(encoding="utf-8").strip()


def hdr():
    return {"Authorization": f"Bearer {key()}", "Content-Type": "application/json"}


def api(method, path, **kw):
    r = requests.request(method, API + path, headers=hdr(), timeout=60, **kw)
    if r.status_code >= 400:
        sys.exit(f"실패: {method} {path} → {r.status_code} {r.text[:400]}")
    return r.json() if r.text.strip() else {}


def pod_ssh(p):
    """v2 포드 → (ip, port) 직접 SSH (22/tcp). 아직 없으면 (None, None)."""
    d = ((p.get("ssh") or {}).get("direct")) or {}
    if d.get("host") and d.get("port") and p.get("status") == "RUNNING":
        return d["host"], d["port"]
    for x in ((p.get("runtime") or {}).get("ports") or []):
        if x.get("private") == 22 and x.get("public") and x.get("ip") and p.get("status") == "RUNNING":
            return x["ip"], x["public"]
    return None, None


def pod_status(p):
    return p.get("status") or p.get("desiredStatus")


def balance():
    q = {"query": "query { myself { clientBalance currentSpendPerHr } }"}
    r = requests.post(GQL, json=q, headers={"Authorization": f"Bearer {key()}"}, timeout=30)
    me = (r.json().get("data") or {}).get("myself") or {}
    return me.get("clientBalance"), me.get("currentSpendPerHr")


def state():
    if not STATE_FILE.exists():
        sys.exit("실패: 띄운 포드가 없어요. python cloud_gpu.py up")
    return json.loads(STATE_FILE.read_text(encoding="utf-8"))


def ssh_base(st):
    return ["ssh", "-i", str(SSH_KEY), "-p", str(st["port"]), "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=15",
            f"root@{st['ip']}"]


def remote(cmd, check=True):
    st = state()
    p = subprocess.run(ssh_base(st) + [cmd])
    if check and p.returncode:
        sys.exit(f"실패: 원격 명령 끝 코드 {p.returncode}")
    return p.returncode


def cmd_key(args):
    KEY_FILE.write_text(args[0].strip(), encoding="utf-8")
    bal, spend = balance()
    if bal is None:
        KEY_FILE.unlink()
        sys.exit("실패: 키가 안 맞아요 (잔액을 못 읽음).")
    print(f"열쇠 저장함. 잔액 ${bal:.2f}, 지금 시간당 ${spend or 0:.2f} 쓰는 중")


def cmd_up(args):
    gpu, hours, cloud, spot, disk, dcs = "4090,3090,5090", 3.0, "COMMUNITY", False, 30, None
    it = iter(args)
    for a in it:
        if a == "--gpu":
            gpu = next(it).lower()
        elif a == "--hours":
            hours = float(next(it))
        elif a == "--secure":
            cloud = "SECURE"
        elif a == "--spot":
            spot = True
        elif a == "--disk":   # /workspace 볼륨 GB (큰 모델 받을 때, 11-13)
            disk = int(next(it))
        elif a == "--dc":     # 데이터센터 고르기 US-IL-1,US-TX-3 (가까운 곳 = 올리기 빠름, 11-17)
            dcs = next(it).split(",")
    if STATE_FILE.exists():
        sys.exit(f"실패: 이미 띄운 포드가 있어요 ({state()['id']}). down 먼저.")
    pub = SSH_KEY.with_suffix(".pub").read_text(encoding="utf-8").strip()
    if spot:
        print("알림: REST v2 엔 스팟이 없어 보통(온디맨드)으로 띄워요.")
    pod, errs = None, []
    for g in gpu.split(","):   # v2 는 포드 하나에 GPU 종류 하나 → 앞에서부터 하나씩 시도
        body = {
            "name": f"qwen-spine-{g}", "image": IMAGE, "cloud": cloud, "gpu": {"id": GPUS.get(g, g), "count": 1},
            "disk": 30, "mounts": {"persistent": {"size": disk, "path": "/workspace"}},
            "ports": ["22/tcp"], "env": {"PUBLIC_KEY": pub},
        }
        if dcs:
            body["dataCenterIds"] = dcs
        r = requests.post(API + "/pods", headers=hdr(), json=body, timeout=60)
        if r.status_code in (200, 201) and r.json().get("id"):
            pod, gpu = r.json(), g
            break
        if r.status_code == 202:   # 줄 서기(큐) → 지우고 다음 GPU
            try:
                requests.delete(API + f"/queued-pods/{r.json().get('id')}", headers=hdr(), timeout=30)
            except Exception:
                pass
        errs.append(f"{g}: {r.status_code} {r.text[:200]}")
    if pod is None:
        sys.exit("실패: 빈 GPU 가 없어요 → " + " | ".join(errs))
    pid = pod["id"]
    STATE_FILE.write_text(json.dumps({"id": pid, "gpu": gpu, "started": time.time(), "hours": hours}), encoding="utf-8")
    print(f"포드 {pid} ({gpu}, {cloud}) 만듦, SSH 기다리는 중…", flush=True)
    for _ in range(90):  # 최대 15분
        time.sleep(10)
        p = api("GET", f"/pods/{pid}")
        ip, port = pod_ssh(p)
        if ip and port:
            st = {"id": pid, "gpu": gpu, "ip": ip, "port": port, "started": time.time(), "hours": hours,
                  "cost_hr": p.get("cost")}
            STATE_FILE.write_text(json.dumps(st), encoding="utf-8")
            if subprocess.run(ssh_base(st) + ["true"], capture_output=True).returncode == 0:
                # 잊고 안 끄는 걸 막는 자동 멈춤 (멈추면 GPU 요금은 끝, 디스크 요금만 조금)
                secs = int(hours * 3600)
                subprocess.run(ssh_base(st) + [f"nohup bash -c 'sleep {secs}; runpodctl stop pod $RUNPOD_POD_ID' >/dev/null 2>&1 &"])
                # 실험이 끝나 일이 없으면: PC 쪽 지킴이가 결과 받고 지움, PC 가 꺼져 있으면 포드가 스스로 멈춤
                subprocess.run(ssh_base(st) + ["cat > /root/idle_guard.sh && chmod +x /root/idle_guard.sh && "
                                               "nohup /root/idle_guard.sh </dev/null >/dev/null 2>&1 &"],
                               input=REMOTE_GUARD.encode(), capture_output=True)
                start_guard(pid)
                print(f"연결됨: root@{ip} -p {port}, 시간당 ${p.get('cost')}, {hours:g}시간 뒤 자동 멈춤, "
                      f"일 없이 {IDLE_MIN}분이면 결과 받고 자동 지움 (붙잡으려면 run \"touch /workspace/.keep\")")
                return
    print("실패: 15분 안에 SSH 가 안 열렸어요. status 로 확인하거나 down 으로 지우세요.")


def cmd_status(args):
    bal, spend = balance()
    print(f"잔액 ${bal:.2f}, 지금 시간당 ${spend or 0:.2f}")
    if STATE_FILE.exists():
        st = state()
        p = api("GET", f"/pods/{st['id']}")
        used = (time.time() - st["started"]) / 3600
        print(f"포드 {st['id']} {st['gpu']} 상태 {pod_status(p)}, {used:.1f}시간째, 자동 멈춤 {st['hours']:g}시간")
    else:
        print("띄운 포드 없음")


def cmd_down(args):
    st = state()
    api("DELETE", f"/pods/{st['id']}")
    STATE_FILE.unlink()
    print(f"포드 {st['id']} 지움, 요금 끝")


def cmd_push(args):
    src = Path(args[0]).resolve()
    dst = args[1] if len(args) > 1 else f"/workspace/{src.name}"
    st = state()
    tar = subprocess.Popen(["tar", "-czf", "-", "--exclude=__pycache__", "--exclude=.git", "-C", str(src.parent), src.name],
                           stdout=subprocess.PIPE)
    p = subprocess.run(ssh_base(st) + [f"mkdir -p {dst} && tar -xzf - -C {dst} --strip-components=1"], stdin=tar.stdout)
    tar.wait()
    print("올림:", dst if p.returncode == 0 else f"실패 {p.returncode}")


def win_tar():
    """Git 의 GNU tar 는 윈도우 드라이브 경로(C:) 를 원격 호스트로 읽어 풀기에 실패한다 → 윈도우 기본 tar(bsdtar) (11-06)"""
    t = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "tar.exe"
    return str(t) if t.exists() else "tar"


def cmd_pull(args):
    src, dst = args[0], Path(args[1])
    dst.mkdir(parents=True, exist_ok=True)
    st = state()
    ssh = subprocess.Popen(ssh_base(st) + [f"tar -czf - -C $(dirname {src}) $(basename {src})"], stdout=subprocess.PIPE)
    # Git Bash 의 GNU tar 는 윈도우 드라이브 경로(C:) 를 원격 호스트로 읽어 실패하므로 윈도우 기본 tar(bsdtar)를 쓴다 (11-06)
    before = sum(1 for _ in dst.rglob("*"))
    p = subprocess.run([win_tar(), "-xzf", "-", "-C", str(dst)], stdin=ssh.stdout)
    ssh.wait()
    got = sum(1 for _ in dst.rglob("*")) - before
    ok = p.returncode == 0 and got > 0
    print("받음:" if ok else "실패:", dst, f"(파일 {got}개, tar {p.returncode}, ssh {ssh.returncode})")
    return ok


def notify(text):
    """Guard notices go to stdout / the guard log only."""
    print(time.strftime("%m-%d %H:%M"), text, flush=True)


def start_guard(pid):
    """PC 쪽 지킴이를 따로 떼어 띄운다 (이 명령·클로드가 끝나도 남게)."""
    flags = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    log = open(GUARD_LOG, "a", encoding="utf-8")
    cmd = [sys.executable, str(Path(__file__).resolve()), "guard", pid]
    if os.name != "nt":
        subprocess.Popen(cmd, start_new_session=True, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                         env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        return
    try:
        subprocess.Popen(cmd, creationflags=flags | 0x01000000, stdout=log, stderr=log, stdin=subprocess.DEVNULL, env=dict(os.environ, PYTHONIOENCODING="utf-8"))  # 작업 묶음에서도 빠짐
    except OSError:
        subprocess.Popen(cmd, creationflags=flags, stdout=log, stderr=log, stdin=subprocess.DEVNULL, env=dict(os.environ, PYTHONIOENCODING="utf-8"))


def cmd_guard(args):
    pid = args[0] if args else state()["id"]
    glog = lambda m: print(time.strftime("%m-%d %H:%M"), pid, m, flush=True)
    glog("지킴이 시작")
    idle = 0
    while True:
        time.sleep(60)
        if not STATE_FILE.exists() or state().get("id") != pid:
            return glog("포드가 이미 지워짐, 지킴이 끝")
        st = state()
        try:
            p = requests.get(f"{API}/pods/{pid}", headers=hdr(), timeout=30)
            if p.status_code == 404:
                STATE_FILE.unlink(missing_ok=True)
                return glog("포드가 없음, 지킴이 끝")
            if pod_status(p.json()) in ("EXITED", "TERMINATED"):
                notify(f"클라우드 GPU 포드 {pid} 가 스스로 멈췄어요(GPU 요금 끝). 결과는 볼륨에 남아 있어요.")
                return glog("포드 멈춤(EXITED), 지킴이 끝")
            r = subprocess.run(ssh_base(st) + [BUSY_SH], capture_output=True, timeout=60)
        except Exception as e:
            glog(f"확인 실패: {e}")
            continue
        if r.returncode:
            continue
        idle = 0 if b"busy" in r.stdout else idle + 1
        if idle < IDLE_MIN:
            continue
        dst = Path.home() / "runpod_results" / f"{pid}_{time.strftime('%m%d_%H%M')}"
        dst.mkdir(parents=True, exist_ok=True)
        ssh = subprocess.Popen(ssh_base(st) + ["cd /workspace && find . -type f -size -200M -print0 | tar -czf - --null -T -"],
                               stdout=subprocess.PIPE)
        ok = subprocess.run([win_tar(), "-xzf", "-", "-C", str(dst)], stdin=ssh.stdout).returncode == 0
        ssh.wait()
        ok = ok and any(dst.rglob("*"))
        if ok:
            api("DELETE", f"/pods/{pid}")
            STATE_FILE.unlink(missing_ok=True)
            glog(f"일 없이 {IDLE_MIN}분 → 결과 {dst} 받고 포드 지움")
            notify(f"클라우드 GPU 실험이 끝나 포드를 지웠어요(요금 끝). 결과 백업: {dst}")
        else:
            requests.post(f"{API}/pods/{pid}/action", headers=hdr(), json={"action": "stop"}, timeout=30)
            glog("결과 받기 실패 → 지우지 않고 멈춤만")
            notify(f"클라우드 GPU 결과 받기에 실패해서 포드 {pid} 를 지우지 않고 멈춰만 뒀어요(GPU 요금 끝).")
        return


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return
    c, args = sys.argv[1], sys.argv[2:]
    if c == "key":
        cmd_key(args)
    elif c == "up":
        cmd_up(args)
    elif c == "status":
        cmd_status(args)
    elif c == "down":
        cmd_down(args)
    elif c == "test":
        remote("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv && "
               "python -c \"import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))\"")
    elif c == "run":
        remote("cd /workspace && " + args[0])
    elif c == "push":
        cmd_push(args)
    elif c == "pull":
        cmd_pull(args)
    elif c == "guard":
        cmd_guard(args)
    elif c == "ssh":
        print(" ".join(ssh_base(state())))
    else:
        sys.exit(f"모르는 명령: {c}")


if __name__ == "__main__":
    main()
