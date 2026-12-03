"""One GPU job at a time: a simple file lock shared by every GPU step (boundary model, Z-Image fill, rig helpers).

Lock file path: settings.GPU_LOCK (env GPU_LOCK). Works on Windows (msvcrt) and POSIX (fcntl).
Set GPU_LOCK_HELD=1 when a parent process already holds the lock.
"""
import os
import time

import settings

LOCK = str(settings.GPU_LOCK)

if os.name == "nt":
    import msvcrt

    def _try_lock(f):
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock(f):
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _try_lock(f):
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(f):
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


class GpuLock:
    def __init__(self, who: str, on_wait=None, timeout: float = 1800):
        self.who, self.on_wait, self.timeout, self.f = who, on_wait, timeout, None

    def __enter__(self):
        if os.environ.get("GPU_LOCK_HELD") == "1":
            return self
        os.makedirs(os.path.dirname(LOCK) or ".", exist_ok=True)
        self.f = open(LOCK, "a+")
        t0 = time.time()
        told = False
        while True:
            try:
                _try_lock(self.f)
                break
            except OSError:
                if not told and self.on_wait:
                    try:
                        self.on_wait(open(LOCK + ".who", encoding="utf-8").read().strip())
                    except Exception:  # noqa: BLE001
                        self.on_wait("")
                    told = True
                if time.time() - t0 > self.timeout:
                    raise TimeoutError("GPU is busy with another job for too long")
                time.sleep(1)
        try:
            open(LOCK + ".who", "w", encoding="utf-8").write(self.who)
        except Exception:  # noqa: BLE001
            pass
        return self

    def __exit__(self, *a):
        if self.f:
            try:
                _unlock(self.f)
            except OSError:
                pass
            self.f.close()
