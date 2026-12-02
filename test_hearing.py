"""Tests for hearing.py (mv2-body 0.7.0). Every expected value was worked out by hand. Apache-2.0."""

import math
import unittest

import hearing
from hearing import FrontBack, candidates, circular_mean_deg, lateral_deg, spread_deg, wrap_deg


def heard(fb, head_yaw, bearing):
    """Feed fb what a flat array would report for a voice at room bearing `bearing`."""
    return fb.observe(head_yaw, yaw_err=lateral_deg(bearing - head_yaw))


class GeometryTests(unittest.TestCase):
    def test_version(self):
        self.assertEqual(hearing.VERSION, "0.7.0")

    def test_wrap(self):
        self.assertAlmostEqual(wrap_deg(190.0), -170.0, places=9)
        self.assertAlmostEqual(wrap_deg(-190.0), 170.0, places=9)
        self.assertAlmostEqual(wrap_deg(180.0), -180.0, places=9)

    def test_lateral_folds_back_onto_front(self):
        self.assertAlmostEqual(lateral_deg(40.0), 40.0, places=6)
        self.assertAlmostEqual(lateral_deg(140.0), 40.0, places=6)    # behind-left reads as front-left
        self.assertAlmostEqual(lateral_deg(120.0), 60.0, places=6)
        self.assertAlmostEqual(lateral_deg(180.0), 0.0, places=6)     # straight behind reads as ahead
        self.assertAlmostEqual(lateral_deg(-160.0), -20.0, places=6)
        self.assertAlmostEqual(lateral_deg(90.0), 90.0, places=6)
        self.assertAlmostEqual(lateral_deg(-90.0), -90.0, places=6)

    def test_candidates(self):
        f, b = candidates(0.0, 40.0)
        self.assertAlmostEqual(f, 40.0, places=9)
        self.assertAlmostEqual(b, 140.0, places=9)
        f, b = candidates(20.0, 60.0)
        self.assertAlmostEqual(f, 80.0, places=9)
        self.assertAlmostEqual(b, 140.0, places=9)
        f, b = candidates(-20.0, -20.0)
        self.assertAlmostEqual(f, -40.0, places=9)
        self.assertAlmostEqual(b, -180.0, places=9)

    def test_circular_mean_and_spread(self):
        self.assertAlmostEqual(circular_mean_deg([140.0, 180.0]), 160.0, places=6)
        self.assertAlmostEqual(spread_deg([140.0, 180.0]), 20.0, places=6)
        self.assertAlmostEqual(abs(circular_mean_deg([170.0, -170.0])), 180.0, places=6)
        self.assertAlmostEqual(spread_deg([170.0, -170.0]), 10.0, places=6)
        self.assertAlmostEqual(circular_mean_deg([40.0]), 40.0, places=6)
        self.assertAlmostEqual(spread_deg([40.0]), 0.0, places=6)


class FrontBackTests(unittest.TestCase):
    def test_one_reading_cannot_tell(self):
        fb = FrontBack()
        heard(fb, 0.0, 40.0)
        v = fb.verdict()
        self.assertEqual(v["side"], "unknown")
        self.assertIsNone(v["bearing"])
        self.assertEqual(v["n"], 1)
        self.assertAlmostEqual(v["turn"], 0.0, places=9)

    def test_voice_in_front(self):
        # Voice at 40 deg. Head 0 -> reads 40; head 20 -> reads 20.
        # Front candidates 40, 40 agree; back candidates 140, 180 drift (spread 20).
        fb = FrontBack()
        heard(fb, 0.0, 40.0)
        heard(fb, 20.0, 40.0)
        v = fb.verdict()
        self.assertEqual(v["side"], "front")
        self.assertAlmostEqual(v["bearing"], 40.0, places=6)
        self.assertAlmostEqual(v["front_spread"], 0.0, places=6)
        self.assertAlmostEqual(v["back_spread"], 20.0, places=6)
        self.assertAlmostEqual(v["turn"], 20.0, places=9)
        self.assertAlmostEqual(fb.steer_err(20.0), 20.0, places=6)

    def test_voice_behind_same_first_reading(self):
        # Voice at 140 deg also reads 40 at head 0, but 60 at head 20.
        # Front candidates 40, 80 (spread 20); back candidates 140, 140 agree.
        fb = FrontBack()
        self.assertAlmostEqual(heard(fb, 0.0, 140.0), 40.0, places=6)
        self.assertAlmostEqual(heard(fb, 20.0, 140.0), 60.0, places=6)
        v = fb.verdict()
        self.assertEqual(v["side"], "back")
        self.assertAlmostEqual(v["bearing"], 140.0, places=6)
        self.assertAlmostEqual(v["front_spread"], 20.0, places=6)
        self.assertAlmostEqual(v["back_spread"], 0.0, places=6)
        self.assertAlmostEqual(fb.steer_err(20.0), 120.0, places=6)

    def test_voice_straight_behind_head_turning_right(self):
        # Voice at 180. Head 0 -> reads 0; head -20 -> relative 200 -> reads -20.
        # Front candidates 0, -40 (spread 20); back candidates 180, 180.
        fb = FrontBack()
        heard(fb, 0.0, 180.0)
        heard(fb, -20.0, 180.0)
        v = fb.verdict()
        self.assertEqual(v["side"], "back")
        self.assertAlmostEqual(abs(v["bearing"]), 180.0, places=6)
        self.assertAlmostEqual(v["front_spread"], 20.0, places=6)
        self.assertAlmostEqual(v["back_spread"], 0.0, places=6)
        self.assertAlmostEqual(v["turn"], 20.0, places=9)

    def test_voice_at_the_side_needs_no_turn(self):
        # One reading of 87: front 87, back 93, 6 apart (within the 8 deg margin) -> 'side', bearing 90.
        fb = FrontBack()
        fb.observe(0.0, yaw_err=87.0)
        v = fb.verdict()
        self.assertEqual(v["side"], "side")
        self.assertAlmostEqual(v["bearing"], 90.0, places=6)
        self.assertAlmostEqual(fb.steer_err(0.0), 90.0, places=6)

    def test_not_enough_turn(self):
        fb = FrontBack()
        heard(fb, 0.0, 40.0)
        heard(fb, 5.0, 40.0)
        v = fb.verdict()
        self.assertEqual(v["side"], "unknown")
        self.assertEqual(v["reason"], "the head has not turned enough yet")

    def test_unclear_readings_stay_unknown(self):
        # Head 0 reads 40, head 16 reads 36 (noisy). Front 40, 52: mean 46, spread 6.
        # Back 140, 160: mean 150, spread 10. 10 - 6 = 4 < 8 -> unknown.
        fb = FrontBack()
        fb.observe(0.0, yaw_err=40.0)
        fb.observe(16.0, yaw_err=36.0)
        v = fb.verdict()
        self.assertEqual(v["side"], "unknown")
        self.assertEqual(v["reason"], "the two sides fit about equally well")
        self.assertAlmostEqual(v["front_spread"], 6.0, places=6)
        self.assertAlmostEqual(v["back_spread"], 10.0, places=6)
        # Steer toward the newest front candidate (52) from head 16: 36.
        self.assertAlmostEqual(fb.steer_err(16.0), 36.0, places=6)

    def test_steer_before_settled(self):
        self.assertIsNone(FrontBack().steer_err(0.0))
        fb = FrontBack()
        fb.observe(0.0, yaw_err=40.0)
        self.assertAlmostEqual(fb.steer_err(0.0), 40.0, places=9)    # the orienting turn is the test
        fb = FrontBack()
        fb.observe(0.0, yaw_err=0.0)
        self.assertAlmostEqual(fb.steer_err(0.0), 20.0, places=9)    # dead ahead or behind: probe left
        fb = FrontBack()
        fb.observe(0.0, yaw_err=-5.0)
        self.assertAlmostEqual(fb.steer_err(0.0), -20.0, places=9)   # probe toward the same side

    def test_probe_then_settle(self):
        # Voice straight behind; the head starts at 0 and is told to probe 20 left.
        fb = FrontBack()
        heard(fb, 0.0, 180.0)
        self.assertAlmostEqual(fb.steer_err(0.0), 20.0, places=9)
        # At head 20 the voice reads 20 (relative 160). Front candidates 0, 40; back 180, 180 -> back.
        self.assertAlmostEqual(heard(fb, 20.0, 180.0), 20.0, places=6)
        v = fb.verdict()
        self.assertEqual(v["side"], "back")
        self.assertAlmostEqual(abs(v["bearing"]), 180.0, places=6)
        self.assertAlmostEqual(fb.steer_err(20.0), 160.0, places=6)

    def test_doa_input(self):
        fb = FrontBack()
        self.assertAlmostEqual(fb.observe(0.0, doa=math.pi / 4), 45.0, places=6)       # left of front
        self.assertAlmostEqual(fb.observe(0.0, doa=3 * math.pi / 4), -45.0, places=6)  # right of front
        self.assertAlmostEqual(fb.observe(0.0, doa=math.pi / 2), 0.0, places=6)

    def test_fold_and_errors(self):
        fb = FrontBack()
        self.assertAlmostEqual(fb.observe(0.0, yaw_err=120.0), 60.0, places=6)
        self.assertRaises(ValueError, fb.observe, 0.0)

    def test_window_and_reset(self):
        fb = FrontBack(max_obs=2)
        fb.observe(0.0, yaw_err=10.0)
        fb.observe(10.0, yaw_err=10.0)
        fb.observe(30.0, yaw_err=10.0)
        self.assertEqual(len(fb.observations), 2)
        self.assertAlmostEqual(fb.turn_deg(), 20.0, places=9)
        fb.reset()
        self.assertEqual(len(fb.observations), 0)
        self.assertEqual(fb.verdict()["reason"], "nothing heard")
        self.assertIsNone(fb.steer_err(0.0))


if __name__ == "__main__":
    unittest.main()
