"""Tests for part motion modes (no GPU, no cloud, no Claude).

    python -m unittest tests.test_part_mode
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rigkit"))
sys.path.insert(0, str(ROOT / "qwen_pipeline"))

import mesh_skin  # noqa: E402
import part_mode  # noqa: E402


def project():
    B = {"root": {"name": "root", "parent": None, "px": 0, "py": 0},
         "shell": {"name": "shell", "parent": "root", "px": 10, "py": 10},
         "tail": {"name": "tail", "parent": "shell", "px": 50, "py": 10},
         "tail_2": {"name": "tail_2", "parent": "tail", "px": 70, "py": 10, "chain": "tail"}}
    P = [{"name": "shell", "bone": "shell", "x": 0, "y": 0, "w": 40, "h": 20},
         {"name": "tail", "bone": "tail", "x": 40, "y": 0, "w": 60, "h": 10}]
    return {"bones": B, "parts": P, "anims": {}}


MODES = {"parts": {"shell": {"mode": "rigid", "why": "hard shell", "pivot": "body"},
                   "tail": {"mode": "bend", "why": "soft tail", "bend_axis": "along", "segments": 2}}, "note": ""}


class PartMode(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        (self.out / "part_mode.json").write_text(json.dumps(MODES), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_hint_names_rigid_and_bend_parts(self):
        with mock.patch.dict(os.environ, {"QWEN_PART_MODE": "1"}):
            t = part_mode.anim_hint(self.out, project())
        self.assertIn("rigid", t)
        self.assertIn("shell", t)
        self.assertIn("tail -> tail_2", t)
        self.assertEqual([e["part"] for e in part_mode.plan_list(self.out)], ["shell", "tail"])

    def test_switch_off(self):
        with mock.patch.dict(os.environ, {"QWEN_PART_MODE": "0"}):
            self.assertEqual(part_mode.anim_hint(self.out, project()), "")
            self.assertIsNone(part_mode.plan_list(self.out))

    def test_mesh_flag_only_when_asked(self):
        S = project()
        with mock.patch.dict(os.environ, {"QWEN_PART_MODE": "1", "QWEN_PART_MODE_MESH": "0"}):
            self.assertFalse(part_mode.mark_mesh(self.out, S, log=lambda *a: None))
        self.assertFalse(any(p.get("rigid") for p in S["parts"]))
        with mock.patch.dict(os.environ, {"QWEN_PART_MODE": "1", "QWEN_PART_MODE_MESH": "1"}):
            self.assertTrue(part_mode.mark_mesh(self.out, S, log=lambda *a: None))
        self.assertEqual([p["name"] for p in S["parts"] if p.get("rigid")], ["shell"])
        with mock.patch.dict(os.environ, {"QWEN_PART_MODE_MESH": "0"}):   # turning it off clears the flag again
            self.assertTrue(part_mode.mark_mesh(self.out, S, log=lambda *a: None))
        self.assertFalse(any(p.get("rigid") for p in S["parts"]))

    def test_rigid_part_gets_one_bone_weights(self):
        S = project()
        S["parts"][0]["rigid"] = True
        M = {"shell": {"v": [[20, 5], [38, 6]], "t": [0, 1, 0], "hull": 2, "lam": [1, 1], "kap": [{"shell": 0.5, "tail": 0.5}] * 2},
             "tail": {"v": [[42, 5], [60, 6]], "t": [0, 1, 0], "hull": 2, "lam": [1, 1], "kap": [{"shell": 0.5, "tail": 0.5}] * 2}}
        self.assertEqual(mesh_skin.weights_stretch(S, M, S["parts"][0]), [[("shell", 1.0)], [("shell", 1.0)]])
        tw = mesh_skin.weights_stretch(S, M, S["parts"][1])   # the bending neighbour still follows the rigid part's bone
        self.assertTrue(all(dict(w).get("shell", 0) > 0 for w in tw))


if __name__ == "__main__":
    unittest.main()
