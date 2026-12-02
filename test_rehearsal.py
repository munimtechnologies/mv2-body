"""Tests for rehearsal.py. Every number below was worked out by hand.

With dt = 0.25 (exact in binary) the attention timing is exact: a look of
3.3 s ends on tick 15 (contact is 3.5 s by then), the glance lasts 1.0 s
(ticks 15-18) and the next look starts on tick 19.
"""

import os
import tempfile
import unittest

import rehearsal
from gaze import image_to_angles
from rehearsal import (FaceTracker, Rehearsal, RECORD_KEYS, angles_to_image,
                       boxes_to_centres)


def run_static(centres, ticks, dt=0.25):
    rh = Rehearsal()
    return [rh.step(dt, centres) for _ in range(ticks)]


class AnglesToImageTests(unittest.TestCase):
    def test_round_trip_with_image_to_angles(self):
        for x, y in ((0.5, -0.3), (-0.9, 0.8), (0.0, 0.0)):
            yaw, pitch = image_to_angles(x, y, 65.0, 50.0)
            bx, by = angles_to_image(yaw, pitch, 65.0, 50.0)
            self.assertAlmostEqual(bx, x, places=9)
            self.assertAlmostEqual(by, y, places=9)

    def test_outside_the_field_of_view_is_none(self):
        # half of 65 degrees is 32.5, so 40 degrees is outside
        self.assertIsNone(angles_to_image(40.0, 0.0, 65.0, 50.0))
        self.assertIsNone(angles_to_image(0.0, -30.0, 65.0, 50.0))
        self.assertIsNotNone(angles_to_image(30.0, 20.0, 65.0, 50.0))


class BoxesTests(unittest.TestCase):
    def test_centre_of_a_box(self):
        # box (0, 0, 100, 100) in a 200 x 100 frame: centre pixel (50, 50)
        # x = 50/200*2 - 1 = -0.5, y = 50/100*2 - 1 = 0
        (cx, cy), = boxes_to_centres([(0, 0, 100, 100)], 200, 100)
        self.assertAlmostEqual(cx, -0.5)
        self.assertAlmostEqual(cy, 0.0)


class TrackerTests(unittest.TestCase):
    def test_ids_follow_faces_and_are_not_reused(self):
        tr = FaceTracker()
        ids = [i for i, _, _ in tr.update(0.1, [(0.0, 0.0), (0.8, 0.0)])]
        self.assertEqual(ids, [1, 2])
        ids = [i for i, _, _ in tr.update(0.1, [(0.05, 0.0), (0.75, 0.0)])]
        self.assertEqual(ids, [1, 2])
        # the same two faces in the other order, plus a newcomer
        out = tr.update(0.1, [(0.75, 0.0), (0.05, 0.0), (-0.8, 0.0)])
        self.assertEqual([i for i, _, _ in out], [2, 1, 3])
        # everyone gone for longer than forget_s: the tracks are dropped
        self.assertEqual(tr.update(1.5, []), [])
        out = tr.update(0.1, [(0.05, 0.0)])
        self.assertEqual([i for i, _, _ in out], [4])

    def test_a_jump_bigger_than_max_jump_is_a_new_face(self):
        tr = FaceTracker(max_jump=0.35)
        tr.update(0.1, [(0.0, 0.0)])
        out = tr.update(0.1, [(0.5, 0.0)])
        self.assertEqual(out[0][0], 2)


class RehearsalTests(unittest.TestCase):
    def test_head_turns_to_a_face_off_to_the_side(self):
        # x = 0.5 is 17.66 degrees to the right (yaw negative). The first
        # saccade needs 0.184 s, so it finishes inside the first 0.25 s tick.
        recs = run_static([(0.5, 0.0)], 12)
        expected = image_to_angles(0.5, 0.0, 65.0, 50.0)[0]
        self.assertLess(expected, -17.0)
        self.assertLess(abs(recs[-1]["head_yaw"] - expected), 1.0)
        self.assertLess(abs(recs[-1]["head_pitch"]), 1.0)
        self.assertEqual([r["kind"] for r in recs], ["face"] * 12)

    def test_look_then_glance_away_then_look_back(self):
        recs = run_static([(0.0, 0.0)], 24)
        kinds = [r["kind"] for r in recs]
        self.assertEqual(kinds[:14], ["face"] * 14)
        self.assertEqual(kinds[14:18], ["avert"] * 4)
        self.assertEqual(kinds[18:], ["face"] * 6)

    def test_log_summary_matches_the_timing(self):
        # 14 look ticks (3.5 s), 4 glance ticks (1.0 s), 6 look ticks (1.5 s)
        summ = rehearsal.summarise_log(run_static([(0.0, 0.0)], 24))
        quiet = summ["quiet"]
        self.assertAlmostEqual(quiet["seconds"], 6.0)
        self.assertAlmostEqual(quiet["look_share"], 5.0 / 6.0)
        self.assertEqual(quiet["look_bouts"], 2)
        self.assertEqual(quiet["away_bouts"], 1)
        self.assertAlmostEqual(quiet["mean_look_s"], 2.5)
        self.assertAlmostEqual(quiet["mean_away_s"], 1.0)
        self.assertAlmostEqual(summ["other_s"], 0.0)

    def test_nobody_in_view(self):
        recs = run_static([], 8)
        self.assertEqual([r["kind"] for r in recs], ["none"] * 8)
        self.assertEqual([r["faces_tracked"] for r in recs], [0] * 8)

    def test_a_record_holds_no_image_data(self):
        rec = run_static([(0.0, 0.0)], 1)[0]
        self.assertEqual(set(rec), set(RECORD_KEYS))
        for value in rec.values():
            self.assertTrue(value is None
                            or isinstance(value, (int, float, str, bool)))

    def test_jsonl_round_trip(self):
        recs = run_static([(0.0, 0.0)], 5)
        with tempfile.TemporaryDirectory(prefix="mv2-rehearsal-test-") as tmp:
            path = os.path.join(tmp, "log.jsonl")
            rehearsal.write_jsonl(path, recs)
            self.assertEqual(rehearsal.read_jsonl(path), recs)


if __name__ == "__main__":
    unittest.main()
