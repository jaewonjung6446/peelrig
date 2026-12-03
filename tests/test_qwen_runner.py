"""Where Qwen-Image-Layered runs: pick_runner() and the local batch command (no GPU, no network)."""
import importlib
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "qwen_pipeline"))
sys.path.insert(0, str(ROOT / "rigkit"))


KEYS = ("QWEN_RUNNER", "QWEN_LOCAL_OFFLOAD", "QWEN_LOCAL_MIN_VRAM", "RUNPOD_API_KEY", "RUNPOD_KEY_FILE")


def load(**env):
    """Reload qwen_pipeline under a clean environment; the environment stays patched until the test ends
    (pick_runner looks for the RunPod key when it is called)."""
    clean = {k: v for k, v in os.environ.items() if k not in KEYS}
    clean.update(env)
    clean.setdefault("RUNPOD_KEY_FILE", str(ROOT / "tests" / "_no_such_key_file"))
    patcher = mock.patch.dict(os.environ, clean, clear=True)
    patcher.start()
    _patchers.append(patcher)
    import qwen_pipeline
    return importlib.reload(qwen_pipeline)


_patchers = []


def tearDownModule():
    while _patchers:
        _patchers.pop().stop()


class Base(unittest.TestCase):
    def tearDown(self):
        while _patchers:
            _patchers.pop().stop()


class PickRunner(Base):
    def test_big_gpu_runs_locally_without_offload(self):
        qp = load()
        self.assertEqual(qp.pick_runner(vram=24)[:2], ("local", "none"))

    def test_16gb_gpu_runs_locally_with_model_offload(self):
        qp = load()
        self.assertEqual(qp.pick_runner(vram=16)[:2], ("local", "model"))

    def test_small_gpu_with_runpod_key_goes_to_cloud(self):
        qp = load(RUNPOD_API_KEY="x" * 20)
        self.assertEqual(qp.pick_runner(vram=8)[0], "cloud")

    def test_small_gpu_without_key_tries_local_sequential(self):
        qp = load()
        runner, off, why = qp.pick_runner(vram=8)
        self.assertEqual((runner, off), ("local", "sequential"))
        self.assertIn("RUNPOD_API_KEY", why)

    def test_forced_cloud_and_local(self):
        self.assertEqual(load(QWEN_RUNNER="cloud").pick_runner(vram=48)[0], "cloud")
        self.tearDown()
        self.assertEqual(load(QWEN_RUNNER="local").pick_runner(vram=8)[:2], ("local", "sequential"))

    def test_offload_override_and_threshold(self):
        self.assertEqual(load(QWEN_LOCAL_OFFLOAD="model").pick_runner(vram=24)[1], "model")
        self.tearDown()
        self.assertEqual(load(QWEN_LOCAL_MIN_VRAM="24").pick_runner(vram=16)[0], "local")  # no key: still local
        self.tearDown()
        self.assertEqual(load(QWEN_LOCAL_MIN_VRAM="24", RUNPOD_API_KEY="k" * 20).pick_runner(vram=16)[0], "cloud")

    def test_qwen_batch_dispatch(self):
        qp = load(QWEN_RUNNER="local")
        with mock.patch.object(qp, "gpu_vram_gb", return_value=24), \
             mock.patch.object(qp, "local_batch", return_value={"ok": 1}) as lb, \
             mock.patch.object(qp, "cloud_batch") as cb:
            self.assertEqual(qp.qwen_batch(["a"]), {"ok": 1})
            lb.assert_called_once()
            cb.assert_not_called()
        self.tearDown()
        qp = load(QWEN_RUNNER="cloud")
        with mock.patch.object(qp, "cloud_batch", return_value={"c": 1}) as cb:
            self.assertEqual(qp.qwen_batch(["a"], dry_run=True), {"c": 1})
            cb.assert_called_once_with(["a"], dry_run=True)


class Worker(unittest.TestCase):
    def test_worker_has_offload_flag(self):
        src = (ROOT / "qwen_pipeline" / "qwen_cloud_run.py").read_text(encoding="utf-8")
        for s in ('"--offload"', "enable_model_cpu_offload", "enable_sequential_cpu_offload"):
            self.assertIn(s, src)


if __name__ == "__main__":
    unittest.main()
