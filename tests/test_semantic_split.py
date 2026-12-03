"""Tests for the semantic split stage (no GPU, no cloud, no Claude: Claude's answer is faked).

    python -m unittest tests.test_semantic_split      (or: python tests/test_semantic_split.py)
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rigkit"))
sys.path.insert(0, str(ROOT / "qwen_pipeline"))

import settings  # noqa: E402
import semantic_split as ss  # noqa: E402
import human_rig  # noqa: E402

H, W = 120, 300


def creature():
    """A side-view 'animal' in one layer: head (left), torso (middle), tail (right), all one connected blob,
    plus a second layer with two separate legs."""
    body = np.zeros((H, W), bool)
    body[30:70, 20:70] = True      # head
    body[40:80, 60:200] = True     # torso
    body[55:65, 190:290] = True    # tail
    legs = np.zeros((H, W), bool)
    legs[80:118, 80:100] = True    # front leg
    legs[80:118, 160:180] = True   # hind leg
    return body, legs


def make_run(tmp):
    R = Path(tmp)
    (R / "qwen").mkdir()
    body, legs = creature()
    src = np.zeros((H, W, 4), np.uint8)
    src[body] = (40, 160, 150, 255)
    src[legs] = (30, 110, 110, 255)
    Image.fromarray(src).save(R / "source.png")
    for i, m in enumerate((body, legs)):
        a = np.zeros((H, W, 4), np.uint8)
        a[m] = (40, 160, 150, 255)
        Image.fromarray(a).save(R / "qwen" / f"layer_{i}_up.png")
    (R / "read.json").write_text(json.dumps({"creature_ko": "test", "anims": [{"name": "idle", "ko": "idle", "how": "x"}]}))
    pick = {"parts": [{"name": "legs_far_dummy", "ko": "x", "layers": [], "z": 0, "keep": "x"},
                      {"name": "body", "ko": "body", "layers": [0], "z": 1, "keep": "teal body"},
                      {"name": "legs", "ko": "legs", "layers": [1], "z": 2, "keep": "teal legs"},
                      {"name": "spare_arm", "ko": "extra", "layers": [], "z": 1.5, "extra": True, "ref": "body", "attach": "body",
                       "box": [0, 0, 10, 10]}]}
    return R, src, pick


SPEC = {"body_plan": "quadruped",
        "split": [{"part": "body", "cuts": [[[65, 20], [65, 100]], [[190, 50], [190, 75]]],
                   "into": [{"name": "head", "points": [[40, 50]]},
                            {"name": "torso", "islands": [1], "points": [[120, 60]]},   # island 1 = the whole blob
                            {"name": "tail", "points": [[250, 60]]}]},
                  {"part": "legs", "into": [{"name": "leg_front", "islands": [1]}, {"name": "leg_hind", "islands": [2]}]}],
        "new_parts": {"head": {"ko": "head", "keep": "head", "complete": "neck under head", "attach": "torso"},
                      "torso": {"ko": "torso", "keep": "torso", "attach": "torso"},
                      "tail": {"ko": "tail", "keep": "tail", "attach": "torso"}},
        "order": ["legs_far_dummy", "tail", "torso", "head", "leg_front", "leg_hind"], "notes": "test"}


class Labels(unittest.TestCase):
    def test_cut_separates_and_island_claim_does_not_swallow_cut_off_parts(self):
        body, _ = creature()
        isl, info = ss.number_islands(body)
        self.assertEqual(len(info), 1)
        subs = ss._norm_spec(SPEC)["split"][0]["into"]
        L, rep = ss.compute_labels(body, np.full((H, W, 3), 200, np.uint8), subs, SPEC["split"][0]["cuts"], isl)
        self.assertEqual(L[50, 40], 1)      # head
        self.assertEqual(L[60, 120], 2)     # torso
        self.assertEqual(L[60, 260], 3)     # tail
        self.assertTrue(all(p > 500 for p in rep["px"]), rep["px"])
        self.assertTrue(((L > 0) == body).all(), "every pixel of the part gets a label, nothing outside")

    def test_short_cut_is_extended_across_the_part(self):
        body, _ = creature()
        line = ss.extend_line([[65, 50], [65, 60]], body)
        self.assertLess(line[0][1], 41)     # walked up out of the torso top (y 40)
        self.assertGreater(line[-1][1], 79)

    def test_two_points_in_one_piece_use_watershed(self):
        m = np.zeros((40, 100), bool)
        m[5:35, 5:95] = True
        img = np.full((40, 100, 3), 220, np.uint8)
        img[:, 50:] = 60                     # a colour edge at x = 50
        L, _ = ss.compute_labels(m, img, [{"points": [[20, 20]]}, {"points": [[80, 20]]}])
        self.assertEqual(L[20, 30], 1)
        self.assertEqual(L[20, 70], 2)
        border = [x for x in range(5, 95) if L[20, x] == 2][0]
        self.assertTrue(45 <= border <= 55, border)

    def test_drop_removes_junk_island(self):
        _, legs = creature()
        isl, _ = ss.number_islands(legs)
        L, rep = ss.compute_labels(legs, np.full((H, W, 3), 200, np.uint8), [{"islands": [1]}], (), isl, drop=[2])
        self.assertEqual(int((L > 0).sum()), int((isl == 1).sum()))
        self.assertGreater(rep["dropped_px"], 0)


class Stage(unittest.TestCase):
    def test_apply_writes_labels_underlap_joints_and_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            R, src, pick = make_run(tmp)
            asked = []

            def ask(prompt, tag):
                asked.append(tag)
                return SPEC if tag == "split" else {"ok": True}
            new = ss.run(R, pick, ask, src, settings.font)
            self.assertEqual(asked, ["split", "split_check"])
            names = [p["name"] for p in new["parts"]]
            self.assertEqual([n for n in names if n != "spare_arm"], SPEC["order"])
            self.assertEqual(sorted(new["split_groups"]), ["body", "legs"])
            self.assertTrue((R / "split" / "body.png").exists())
            # back part of each seam gets an underlap strip: torso under the head, tail under the torso
            self.assertTrue((R / "split" / "under_torso.png").exists())
            self.assertTrue((R / "split" / "under_tail.png").exists())
            self.assertFalse((R / "split" / "under_head.png").exists())
            P = {p["name"]: p for p in new["parts"]}
            self.assertEqual(P["head"]["joint"]["parent"], "torso")
            self.assertAlmostEqual(P["head"]["joint"]["at"][0], 65, delta=4)
            self.assertIsNone(P["torso"]["attach"])           # attach to itself is dropped
            self.assertEqual(P["spare_arm"]["ref"], "torso")  # extra part re-attached to the biggest piece
            self.assertEqual(new["body_plan"], "quadruped")
            self.assertEqual([p["z"] for p in new["parts"]], list(range(len(new["parts"]))))
            self.assertTrue((R / "split" / "parts_after_split.png").exists())

    def test_nothing_to_cut_keeps_the_pick(self):
        with tempfile.TemporaryDirectory() as tmp:
            R, src, pick = make_run(tmp)
            new = ss.run(R, pick, lambda pr, tag: {"body_plan": "humanoid", "split": []}, src, settings.font)
            self.assertEqual(new["parts"], pick["parts"])
            self.assertEqual(new["split_done"], "none")

    def test_zfill_coverage_follows_labels(self):
        import zfill
        with tempfile.TemporaryDirectory() as tmp:
            R, src, pick = make_run(tmp)
            new = ss.run(R, pick, lambda pr, tag: SPEC if tag == "split" else {"ok": True}, src, settings.font)
            parts = [p for p in new["parts"] if not p.get("extra")]
            cov, lay, log = ss.split_coverage(R, parts, new["split_groups"], lambda ps: zfill.coverage(R, ps, (H, W), None))
            self.assertTrue(cov["head"][50, 40] and not cov["torso"][50, 40])
            self.assertTrue(cov["tail"][60, 260] and not cov["head"][60, 260])
            self.assertTrue(cov["leg_front"][100, 90] and not cov["leg_hind"][100, 90])
            body, legs = creature()
            union = np.zeros((H, W), bool)
            for n in ("head", "torso", "tail"):
                union |= cov[n]
            self.assertTrue((union == body).all())
            self.assertEqual(int((cov["head"] & cov["torso"]).sum()), 0)

    def test_shared_layer_uses_the_parts_real_coverage(self):
        # regression (12-03 wrench_wanderer): two parts share a layer through boundary pieces; the split view and cut must use
        # only this part's pieces, not the whole layer (else Claude sees the head inside "legs" and redistributes everything)
        with tempfile.TemporaryDirectory() as tmp:
            R, src, pick = make_run(tmp)
            pieces = np.full((H, W), -1, np.int32)
            pieces[:, :65] = 0            # head side
            pieces[:, 65:] = 1            # torso + tail side
            pick["parts"][1]["pieces"] = [1]                       # body = pieces 1 of layer 0
            pick["parts"].append({"name": "head_only", "ko": "h", "layers": [0], "z": 3, "pieces": [0], "keep": "h"})
            cov = ss.part_covers(R, pick, (H, W), pieces)
            self.assertFalse(cov["body"][50, 40])
            self.assertTrue(cov["head_only"][50, 40])
            spec = {"split": [{"part": "body", "cuts": [[[190, 50], [190, 75]]],
                               "into": [{"name": "torso", "points": [[120, 60]]}, {"name": "tail", "points": [[250, 60]]}]}]}
            groups, members, reports = ss.compute(R, pick, ss._norm_spec(spec), src, pieces)
            L = reports["body"][0]
            self.assertEqual(int(L[50, 40]), 0)          # the head is not in the body's label map
            self.assertEqual(int(L[60, 120]), 1)
            self.assertEqual(int(L[60, 250]), 2)

    def test_piece_merges_into_an_existing_part(self):
        # regression (12-03 lantern_bot): Claude moved a boot tip from "body" to the existing "legs"; it must merge, not
        # become a second part "legs_s"
        with tempfile.TemporaryDirectory() as tmp:
            R, src, pick = make_run(tmp)
            spec = {"split": [{"part": "body", "cuts": [[[190, 50], [190, 75]]],
                               "into": [{"name": "body_main", "points": [[120, 60]]}, {"name": "legs", "points": [[250, 60]]}]}],
                    "order": ["legs_far_dummy", "body_main", "legs"]}
            new = ss.run(R, pick, lambda pr, tag: spec if tag == "split" else {"ok": True}, src, settings.font)
            names = [p["name"] for p in new["parts"]]
            self.assertEqual(names.count("legs"), 1)
            self.assertNotIn("legs_s", names)
            legs = next(p for p in new["parts"] if p["name"] == "legs")
            self.assertEqual(sorted(map(tuple, legs["split_of"])), [("body", 2), ("legs", 1)])
            self.assertEqual(legs["keep"], "teal legs")

    def test_switch_off(self):
        old = os.environ.get("QWEN_SEMANTIC_SPLIT")
        try:
            os.environ["QWEN_SEMANTIC_SPLIT"] = "0"
            self.assertFalse(ss.on())
            os.environ["QWEN_SEMANTIC_SPLIT"] = "1"
            self.assertTrue(ss.on())
        finally:
            if old is None:
                os.environ.pop("QWEN_SEMANTIC_SPLIT", None)
            else:
                os.environ["QWEN_SEMANTIC_SPLIT"] = old


class BodyTail(unittest.TestCase):
    def test_body_tail_names(self):
        self.assertTrue(human_rig.body_tail("tail"))
        self.assertTrue(human_rig.body_tail("dragon_tail"))
        for n in ("ponytail", "twintail_l", "coat_tail", "hair_tail", "detail"):
            self.assertFalse(human_rig.body_tail(n), n)
        self.assertEqual(human_rig.phys_kind("tail"), "tail")
        self.assertEqual(human_rig.phys_kind("ponytail"), "hair")


if __name__ == "__main__":
    unittest.main()
