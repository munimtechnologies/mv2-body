# test_gaze.py - unit tests for gaze.py (mv2-body). Apache-2.0.
# MV2 of Munim, Inc. Made with AI agents working in his name.
import math
import unittest

import gaze
from gaze import GazeController


class TestGeometry(unittest.TestCase):
    def test_image_centre_is_zero(self):
        yaw, pitch = gaze.image_to_angles(0.0, 0.0, 90.0, 60.0)
        self.assertAlmostEqual(yaw, 0.0, places=9)
        self.assertAlmostEqual(pitch, 0.0, places=9)

    def test_image_edges(self):
        yaw, pitch = gaze.image_to_angles(1.0, 0.0, 90.0, 60.0)
        self.assertAlmostEqual(yaw, -45.0, places=9)   # right of centre -> turn right
        self.assertAlmostEqual(pitch, 0.0, places=9)
        yaw, pitch = gaze.image_to_angles(0.0, 1.0, 90.0, 60.0)
        self.assertAlmostEqual(pitch, -30.0, places=9)  # below centre -> look down

    def test_image_half_left(self):
        yaw, _ = gaze.image_to_angles(-0.5, 0.0, 90.0, 60.0)
        self.assertAlmostEqual(yaw, math.degrees(math.atan(0.5)), places=9)
        self.assertAlmostEqual(yaw, 26.565051, places=5)

    def test_bad_fov(self):
        with self.assertRaises(ValueError):
            gaze.image_to_angles(0.0, 0.0, 0.0, 60.0)
        with self.assertRaises(ValueError):
            gaze.image_to_angles(0.0, 0.0, 90.0, 180.0)

    def test_doa(self):
        self.assertAlmostEqual(gaze.doa_to_yaw_err(0.0), 90.0, places=9)
        self.assertAlmostEqual(gaze.doa_to_yaw_err(math.pi / 2), 0.0, places=9)
        self.assertAlmostEqual(gaze.doa_to_yaw_err(math.pi), -90.0, places=9)


class TestProfiles(unittest.TestCase):
    def test_minimum_jerk_values(self):
        self.assertEqual(gaze.minimum_jerk(0.0), 0.0)
        self.assertAlmostEqual(gaze.minimum_jerk(1.0), 1.0, places=12)
        self.assertAlmostEqual(gaze.minimum_jerk(0.5), 0.5, places=12)
        self.assertAlmostEqual(gaze.minimum_jerk(0.25), 0.103515625, places=12)
        self.assertEqual(gaze.minimum_jerk(-1.0), 0.0)
        self.assertAlmostEqual(gaze.minimum_jerk(2.0), 1.0, places=12)

    def test_minimum_jerk_monotone(self):
        values = [gaze.minimum_jerk(i / 100.0) for i in range(101)]
        for a, b in zip(values, values[1:]):
            self.assertLessEqual(a, b)

    def test_saccade_duration(self):
        self.assertAlmostEqual(gaze.saccade_duration_s(10.0), 0.043, places=9)
        self.assertAlmostEqual(gaze.saccade_duration_s(-10.0), 0.043, places=9)
        self.assertAlmostEqual(gaze.saccade_duration_s(0.0), 0.021, places=9)
        # speed-limited: 1.875 * 10 / 180
        self.assertAlmostEqual(gaze.saccade_duration_s(10.0, 180.0), 0.1041667, places=6)
        # main sequence wins when the robot is fast: 2.2*40+21 = 109 ms > 75 ms
        self.assertAlmostEqual(gaze.saccade_duration_s(40.0, 1000.0), 0.109, places=9)


class TestController(unittest.TestCase):
    def test_pursuit_small_error(self):
        c = GazeController()
        cmd = c.step(0.01, (2.0, 0.0))
        self.assertEqual(cmd.mode, "pursuit")
        self.assertAlmostEqual(cmd.head_yaw, 0.08, places=9)
        self.assertAlmostEqual(cmd.body_yaw, 0.0, places=9)
        cmd = c.step(0.01, (0.0, -1.0))
        self.assertAlmostEqual(cmd.head_pitch, -0.04, places=9)

    def test_pursuit_speed_cap(self):
        c = GazeController(pursuit_max_dps=10.0)
        cmd = c.step(0.1, (4.0, 0.0))
        self.assertAlmostEqual(cmd.head_yaw, 1.0, places=9)

    def test_pursuit_no_overshoot(self):
        c = GazeController(pursuit_gain=20.0)
        cmd = c.step(0.1, (1.0, 0.0))
        self.assertAlmostEqual(cmd.head_yaw, 1.0, places=9)

    def test_saccade_and_suppression(self):
        c = GazeController()
        cmd = c.step(0.01, (20.0, 0.0))
        self.assertEqual(cmd.mode, "saccade")
        steps = 1
        while c._saccade is not None and steps < 100:
            # wild observations mid-saccade must be ignored
            c.step(0.01, (99.0, 99.0))
            steps += 1
        self.assertEqual(steps, 21)  # 1.875 * 20 / 180 = 0.2083 s
        self.assertAlmostEqual(c.head_yaw, 20.0, places=9)
        self.assertAlmostEqual(c.head_pitch, 0.0, places=9)
        self.assertAlmostEqual(c.body_yaw, 0.0, places=9)

    def test_saccade_midpoint_is_half_way(self):
        c = GazeController(max_speed_dps=None)
        c.step(0.001, (30.0, 0.0))  # duration 2.2*30+21 = 87 ms
        for _ in range(42):
            c.step(0.001, None)
        # 43.5 ms would be exactly half; after 43 ms we are just below 15
        self.assertLess(c.head_yaw, 15.0)
        self.assertGreater(c.head_yaw, 14.0)

    def test_pitch_limit(self):
        c = GazeController()
        c.step(0.01, (0.0, 60.0))
        for _ in range(99):
            cmd = c.step(0.01, None)
            self.assertLessEqual(cmd.head_pitch, 40.0 + 1e-9)
        self.assertAlmostEqual(c.head_pitch, 40.0, places=6)
        self.assertEqual(c.mode, "hold")

    def _track(self, target, seconds=10.0, dt=0.01):
        c = GazeController()
        for _ in range(int(round(seconds / dt))):
            err = (target - c.head_yaw, 0.0 - c.head_pitch)
            cmd = c.step(dt, err)
            self.assertLessEqual(abs(cmd.head_yaw - cmd.body_yaw), 65.0 + 1e-9)
            self.assertLessEqual(abs(cmd.body_yaw), 160.0 + 1e-9)
            self.assertLessEqual(abs(cmd.head_yaw), 180.0 + 1e-9)
        return c

    def test_body_follows_far_left(self):
        c = self._track(170.0)
        self.assertAlmostEqual(c.head_yaw, 170.0, delta=0.5)
        self.assertAlmostEqual(c.body_yaw, 130.0, delta=0.5)

    def test_body_follows_far_right(self):
        c = self._track(-170.0)
        self.assertAlmostEqual(c.head_yaw, -170.0, delta=0.5)
        self.assertAlmostEqual(c.body_yaw, -130.0, delta=0.5)

    def test_hold_then_idle(self):
        c = GazeController()
        c.step(0.01, (1.0, 0.0))
        held_yaw = c.head_yaw
        for _ in range(149):
            cmd = c.step(0.01, None)
        self.assertEqual(cmd.mode, "hold")
        self.assertAlmostEqual(cmd.head_yaw, held_yaw, places=12)
        for _ in range(2):
            cmd = c.step(0.01, None)
        self.assertIn(cmd.mode, ("idle", "idle-saccade"))

    def _idle_run(self, seed):
        c = GazeController(seed=seed)
        out = []
        for _ in range(400):
            cmd = c.step(0.05, None)
            out.append((round(cmd.head_yaw, 9), round(cmd.head_pitch, 9), cmd.mode))
            self.assertLessEqual(abs(cmd.head_pitch), 7.5 + 1e-9)
            self.assertLessEqual(abs(cmd.head_yaw - cmd.body_yaw), 15.0 + 1e-9)
            self.assertAlmostEqual(cmd.body_yaw, 0.0, places=12)
        return out

    def test_idle_is_deterministic_and_alive(self):
        a = self._idle_run(7)
        b = self._idle_run(7)
        self.assertEqual(a, b)
        self.assertIn("idle-saccade", [m for _, _, m in a])
        self.assertNotEqual(a, self._idle_run(8))

    def test_observe_image(self):
        c = GazeController(hfov_deg=90.0, vfov_deg=60.0)
        yaw, pitch = c.observe_image(1.0, 0.0)
        self.assertAlmostEqual(yaw, -45.0, places=9)

    def test_bad_arguments(self):
        c = GazeController()
        with self.assertRaises(ValueError):
            c.step(0.0, None)
        with self.assertRaises(ValueError):
            GazeController(body_follow_deg=70.0)

    def test_command_dict(self):
        d = GazeController().step(0.01, None).as_dict()
        self.assertEqual(sorted(d), ["body_yaw", "head_pitch", "head_yaw", "mode"])


if __name__ == "__main__":
    unittest.main()
