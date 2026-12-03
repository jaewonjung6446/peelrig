"""Tests for the animation fixes and extra parts (no GPU, no cloud, no Claude).

    python -m unittest tests.test_anim_fixes      (or: python tests/test_anim_fixes.py)
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rigkit"))
sys.path.insert(0, str(ROOT / "qwen_pipeline"))

import mesh_skin  # noqa: E402
import spine_auto  # noqa: E402
import human_rig  # noqa: E402


def bone(name, parent, px, py, **kw):
    return {"name": name, "parent": parent, "px": px, "py": py, **kw}


class MeshWeights(unittest.TestCase):
    def S(self):
        return {"bones": {"root": bone("root", None, 0, 0), "a": bone("a", "root", 10, 10), "b": bone("b", "root", 50, 10)},
                "parts": [{"name": "P", "bone": "a", "x": 0, "y": 0, "w": 40, "h": 20},
                          {"name": "Q", "bone": "b", "x": 30, "y": 0, "w": 40, "h": 20}], "anims": {}}

    def test_every_vertex_blends_the_neighbour(self):
        # regression: the per-vertex list `own` used to overwrite the limbOwn flag, so from the 2nd vertex on
        # neighbour parts were skipped (Python weights differed from the rig page)
        M = {"P": {"v": [[20, 5], [22, 6], [24, 7]], "t": [0, 1, 2], "hull": 3, "lam": [1, 1, 1],
                   "kap": [{"P": 0.5, "Q": 0.5}] * 3}}
        w = mesh_skin.weights_stretch(self.S(), M, self.S()["parts"][0])
        for ws in w:
            self.assertAlmostEqual(dict(ws).get("b", 0.0), 0.5, places=6)

    def test_prop_is_one_bone_and_not_pulled(self):
        S = self.S()
        S["parts"][1]["prop"] = True
        M = {"P": {"v": [[20, 5]], "t": [], "hull": 0, "lam": [1], "kap": [{"P": 0.5, "Q": 0.5}]},
             "Q": {"v": [[40, 5]], "t": [], "hull": 0, "lam": [1], "kap": [{"P": 0.5, "Q": 0.5}]}}
        self.assertEqual(mesh_skin.weights_stretch(S, M, S["parts"][1]), [[("b", 1.0)]])
        self.assertEqual(mesh_skin.weights_stretch(S, M, S["parts"][0]), [[("a", 1.0)]])   # P ignores the prop's kappa

    def test_mesh_pose_identity(self):
        S = self.S()
        M = {"P": {"v": [[0, 0], [40, 0], [40, 20], [0, 20]], "t": [0, 1, 2, 0, 2, 3], "hull": 4, "lam": [0] * 4, "kap": [{}] * 4}}
        mp = mesh_skin.MeshPose(S, M, ["P"])
        I = [1, 0, 0, 1, 0, 0]
        x0, y0, qx, qy = mp.pose("P", {"root": I, "a": I, "b": I}, (200, 200), 50)
        ys, xs = np.nonzero(~np.isnan(qx))
        self.assertTrue(len(xs) > 800)   # mesh + ring
        np.testing.assert_allclose(qx[ys, xs], xs + x0 - 50, atol=1e-3)
        np.testing.assert_allclose(qy[ys, xs], ys + y0 - 50, atol=1e-3)
        # ring: a pixel 10 px outside the hull (above it) still maps back to the rest pose
        self.assertAlmostEqual(float(qy[50 - 10 - y0, 20 + 50 - x0]), -10.0, places=3)

    def test_mesh_pose_moves_with_bone(self):
        S = self.S()
        M = {"P": {"v": [[0, 0], [40, 0], [40, 20], [0, 20]], "t": [0, 1, 2, 0, 2, 3], "hull": 4, "lam": [0] * 4, "kap": [{}] * 4}}
        mp = mesh_skin.MeshPose(S, M, ["P"])
        T = [1, 0, 0, 1, 7, 3]   # bone a moved by (7, 3)
        x0, y0, qx, qy = mp.pose("P", {"root": [1, 0, 0, 1, 0, 0], "a": T, "b": T}, (200, 200), 0)
        X, Y = 7 + 10, 3 + 10   # posed pixel -> rest (10, 10)
        self.assertAlmostEqual(float(qx[Y - y0, X - x0]), 10.0, places=3)
        self.assertAlmostEqual(float(qy[Y - y0, X - x0]), 10.0, places=3)


class Props(unittest.TestCase):
    def test_mark_props_strips_chain(self):
        import qwen_rig
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "pick.json").write_text(json.dumps({"parts": [{"name": "wrench", "rigid": True}, {"name": "arm", "rigid": False}]}))
            (out / "layout.json").write_text(json.dumps([{"name": "wrench", "rigid": True}, {"name": "arm"}]))
            S = {"bones": {"root": bone("root", None, 0, 0), "arm": bone("arm", "root", 0, 0),
                           "arm_3": bone("arm_3", "arm", 5, 5, chain="arm", limb=True),
                           "wrench": bone("wrench", "arm_3", 5, 5), "wrench_2": bone("wrench_2", "wrench", 5, 50, chain="wrench"),
                           "wrench_3": bone("wrench_3", "wrench_2", 5, 90, chain="wrench")},
                 "parts": [{"name": "arm", "bone": "arm"}, {"name": "wrench", "bone": "wrench"}],
                 "human": {"physics": [{"bone": "wrench_2"}]}, "anims": {}}
            self.assertTrue(qwen_rig.mark_props(out, S, log=lambda *a: None))
            self.assertTrue(S["parts"][1]["prop"])
            self.assertNotIn("prop", S["parts"][0])
            self.assertNotIn("wrench_2", S["bones"])
            self.assertNotIn("wrench_3", S["bones"])
            self.assertIn("arm_3", S["bones"])   # limb links stay
            self.assertEqual(S["human"]["physics"], [])
            self.assertEqual(human_rig.roles(S)["wrench"], "prop")

    def test_face_parts_never_props(self):
        import qwen_rig
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "pick.json").write_text(json.dumps({"parts": [{"name": "eye", "rigid": True}, {"name": "lantern", "rigid": True}]}))
            (out / "layout.json").write_text(json.dumps([{"name": "eye", "rigid": True}, {"name": "lantern", "rigid": True}]))
            S = {"bones": {"root": bone("root", None, 0, 0), "eye": bone("eye", "root", 0, 0), "lantern": bone("lantern", "root", 0, 0)},
                 "parts": [{"name": "eye", "bone": "eye", "prop": True}, {"name": "lantern", "bone": "lantern"}], "anims": {}}
            qwen_rig.mark_props(out, S, log=lambda *a: None)
            self.assertNotIn("prop", S["parts"][0])   # blink scales sy only, so eyes stay normal parts (old mark removed)
            self.assertTrue(S["parts"][1]["prop"])

    def test_prop_scale_stays_uniform(self):
        S = {"bones": {"root": bone("root", None, 0, 0), "w": bone("w", "root", 0, 0)},
             "parts": [{"name": "w", "bone": "w", "prop": True}], "human": {"ik": [], "physics": [], "limbs": []},
             "anims": {"a": {"dur": 1.0, "bones": {"w": [{"t": 0, "r": 0, "x": 0, "y": 0, "sx": 1, "sy": 1},
                                                         {"t": 0.5, "r": 0, "x": 0, "y": 0, "sx": 0.74, "sy": 1.3}]}}}}
        human_rig.post_anim(S, "a", None, log=lambda *a: None)
        self.assertTrue(all(abs(q["sx"] - q["sy"]) < 1e-6 for q in S["anims"]["a"]["bones"]["w"]))


class Slots(unittest.TestCase):
    def test_flash_capped(self):
        S = {"parts": [{"name": "a"}, {"name": "b"}]}
        out = spine_auto.clean_slots(S, {"*": [{"t": 0, "flash": 0.8}, {"t": 0.1, "flash": 0}]}, 1.0)
        self.assertLessEqual(out["a"][0]["flash"], spine_auto.FLASH_MAX)

    def test_page_has_group_fade_and_export_guard(self):
        html = (ROOT / "rigkit" / "rig_template.html").read_text(encoding="utf-8")
        self.assertIn("function groupAlpha", html)
        self.assertIn("NOFADE", html)
        self.assertIn("if ($(i)) $(i).style.display", (ROOT / "rigkit" / "spine_auto.py").read_text(encoding="utf-8"))


class Extras(unittest.TestCase):
    def test_clean_extras(self):
        import qwen_pipeline as qp
        rec = {"parts": [{"name": "body"}, {"name": "left_arm"}],
               "extra": [{"name": "right arm back", "box": [-20, 10, 120, 300], "ref": "left_arm", "flip": True, "z": -0.5},
                         {"name": "body", "box": [0, 0, 50, 50]},                 # name clash -> renamed
                         {"name": "mouth", "box": [5, 5, 6, 6]},                  # too small -> dropped
                         {"name": "x1", "box": [0, 0, 30, 30], "ref": "nope", "flip": True},
                         {"name": "x2", "box": [0, 0, 30, 30]}]}
        ex = qp.clean_extras(rec, (100, 400), log=lambda *a: None)
        self.assertEqual([e["name"] for e in ex], ["right_arm_back", "body_x"])   # at most 3 looked at, the small one dropped
        self.assertEqual(ex[0]["box"], [0, 10, 100, 300])
        self.assertTrue(ex[0]["extra"] and ex[0]["flip"] and ex[0]["ref"] == "left_arm" and ex[0]["layers"] == [])
        ex2 = qp.clean_extras({"parts": [], "extra": [{"name": "x1", "box": [0, 0, 30, 30], "ref": "nope", "flip": True}]}, (100, 100))
        self.assertIsNone(ex2[0]["ref"])
        self.assertFalse(ex2[0]["flip"])

    def test_extra_base_flips_and_fits(self):
        import zfill
        with tempfile.TemporaryDirectory() as d:
            R = Path(d)
            (R / "parts").mkdir()
            a = np.zeros((100, 100, 4), np.uint8)
            a[10:30, 10:20] = (255, 0, 0, 255)      # left half red
            a[10:30, 20:30] = (0, 0, 255, 255)      # right half blue
            Image.fromarray(a).save(R / "parts" / "arm.png")
            b = zfill.extra_base(R, {"ref": "arm", "flip": True, "box": [50, 50, 90, 90]}, (100, 100))
            ys, xs = np.nonzero(b[..., 3])
            self.assertTrue(xs.min() >= 50 and xs.max() < 90 and ys.min() >= 50 and ys.max() < 90)
            row = b[int(ys.mean())]
            left = row[xs.min() + 1]
            self.assertGreater(int(left[2]), int(left[0]))   # flipped: blue now on the left
            self.assertIsNone(zfill.extra_base(R, {"ref": None, "box": [0, 0, 10, 10]}, (100, 100)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
