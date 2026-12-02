# test_attention.py - unit tests for attention.py (mv2-body). Apache-2.0.
# MV2 of Munim, Inc. Made with AI agents working in his name.
import math
import unittest

from attention import AttentionSelector, wrap_deg
from gaze import GazeController

# hfov 90 / vfov 60 make the geometry easy: x = -1 is 45 deg to the left.
FOV = {"hfov_deg": 90.0, "vfov_deg": 60.0}


def run(att, steps, dt, faces=(), sound=None, head_yaw=0.0, head_pitch=0.0):
    out = None
    for _ in range(steps):
        out = att.step(dt, head_yaw, head_pitch, faces, sound)
    return out


class TestHelpers(unittest.TestCase):
    def test_wrap(self):
        self.assertAlmostEqual(wrap_deg(190.0), -170.0, places=9)
        self.assertAlmostEqual(wrap_deg(-190.0), 170.0, places=9)
        self.assertAlmostEqual(wrap_deg(12.0), 12.0, places=9)
        self.assertAlmostEqual(wrap_deg(-12.0), -12.0, places=9)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            AttentionSelector(hfov_deg=0.0)
        with self.assertRaises(ValueError):
            AttentionSelector(aversion_s=0.0)
        with self.assertRaises(ValueError):
            AttentionSelector().step(0.0, 0.0, 0.0)

    def test_nothing(self):
        d = AttentionSelector().step(0.1, 0.0, 0.0)
        self.assertEqual(d.kind, "none")
        self.assertIsNone(d.err)
        self.assertEqual(sorted(d.as_dict()), ["err", "face_id", "kind", "reason"])


class TestChoosing(unittest.TestCase):
    def test_single_face_centre(self):
        d = AttentionSelector(**FOV).step(0.1, 0.0, 0.0, [("A", 0.0, 0.0)])
        self.assertEqual((d.kind, d.face_id), ("face", "A"))
        self.assertAlmostEqual(d.err[0], 0.0, places=9)
        self.assertAlmostEqual(d.err[1], 0.0, places=9)

    def test_no_flicker_between_equal_faces(self):
        att = AttentionSelector(**FOV)
        faces = [("A", -0.5, 0.0), ("B", 0.5, 0.0)]
        for _ in range(30):  # 3.0 s, shorter than one mutual-gaze bout
            d = att.step(0.1, 0.0, 0.0, faces)
            self.assertEqual((d.kind, d.face_id), ("face", "A"))

    def test_newcomer_draws_a_look(self):
        att = AttentionSelector(**FOV)
        run(att, 50, 0.1, [("A", 0.0, 0.0)])          # A alone for 5 s
        d = att.step(0.1, 0.0, 0.0, [("A", 0.0, 0.0), ("B", -1.0, 0.0)])
        self.assertEqual((d.kind, d.face_id), ("face", "B"))
        self.assertAlmostEqual(d.err[0], 45.0, places=6)
        self.assertEqual(d.reason, "someone new")
        for _ in range(20):                            # B stays the target
            d = att.step(0.1, 0.0, 0.0, [("A", 0.0, 0.0), ("B", -1.0, 0.0)])
            self.assertEqual(d.face_id, "B")

    def test_speaker_takes_over(self):
        att = AttentionSelector(**FOV)
        faces = [("A", 0.0, 0.0), ("B", -1.0, 0.0)]    # A straight ahead, B at +45
        d = run(att, 20, 0.1, faces)
        self.assertEqual(d.face_id, "A")
        d = att.step(0.1, 0.0, 0.0, faces, {"yaw_err": 40.0, "speech": True})
        self.assertEqual(att.speaker(), "B")
        self.assertEqual((d.kind, d.face_id), ("face", "B"))
        self.assertAlmostEqual(d.err[0], 45.0, places=6)
        self.assertAlmostEqual(d.err[1], 0.0, places=9)
        self.assertEqual(d.reason, "listening to the speaker")

    def test_unseen_voice_then_back(self):
        att = AttentionSelector(**FOV)
        run(att, 20, 0.1, [("A", 0.0, 0.0)])
        d = att.step(0.1, 0.0, 10.0, [("A", 0.0, 0.0)], {"yaw_err": -80.0, "speech": True})
        self.assertEqual(d.kind, "voice")
        self.assertAlmostEqual(d.err[0], -80.0, places=9)
        self.assertAlmostEqual(d.err[1], -10.0, places=9)
        d = att.step(0.1, 0.0, 0.0, [("A", 0.0, 0.0)])
        self.assertEqual(d.kind, "voice")           # speech is remembered for 1.5 s
        d = run(att, 20, 0.1, [("A", 0.0, 0.0)])
        self.assertEqual((d.kind, d.face_id), ("face", "A"))

    def test_doa_input(self):
        d = AttentionSelector().step(0.1, 0.0, 0.0, (), {"doa": 0.0, "speech": True})
        self.assertEqual(d.kind, "voice")
        self.assertAlmostEqual(d.err[0], 90.0, places=9)

    def test_non_speech_sound_is_ignored(self):
        d = AttentionSelector().step(0.1, 0.0, 0.0, (), {"yaw_err": 30.0, "speech": False})
        self.assertEqual(d.kind, "none")


class TestMemoryAndAversion(unittest.TestCase):
    def test_room_frame_memory(self):
        att = AttentionSelector(**FOV)
        att.step(0.1, 0.0, 0.0, [("A", -1.0, 0.0)])   # seen at +45 deg
        d = att.step(0.1, 30.0, 0.0, [])               # head has turned to +30
        self.assertEqual(d.face_id, "A")
        self.assertAlmostEqual(d.err[0], 15.0, places=6)

    def test_forget(self):
        att = AttentionSelector(**FOV)
        att.step(0.25, 0.0, 0.0, [("A", 0.0, 0.0)])
        d = run(att, 4, 0.25)                          # t = 1.25: 1.0 s unseen
        self.assertEqual(d.kind, "face")
        d = att.step(0.25, 0.0, 0.0, [])               # t = 1.5: forgotten
        self.assertEqual(d.kind, "none")

    def test_mutual_gaze_breaks(self):
        att = AttentionSelector(mutual_gaze_s=1.0, aversion_s=0.5, **FOV)
        kinds = []
        for _ in range(9):
            d = att.step(0.25, 0.0, 0.0, [("A", 0.0, 0.0)])
            kinds.append(d.kind)
            if d.kind == "avert":
                self.assertAlmostEqual(abs(d.err[0]), 12.0, places=9)
                self.assertAlmostEqual(d.err[1], -6.0, places=9)
        self.assertEqual(kinds, ["face", "face", "face", "avert", "avert",
                                 "face", "face", "face", "avert"])

    def test_speaker_held_longer(self):
        att = AttentionSelector(mutual_gaze_s=1.0, listen_gaze_s=2.0, **FOV)
        kinds = [att.step(0.25, 0.0, 0.0, [("A", 0.0, 0.0)],
                          {"yaw_err": 0.0, "speech": True}).kind for _ in range(8)]
        self.assertEqual(kinds, ["face"] * 7 + ["avert"])


class TestWithGaze(unittest.TestCase):
    def test_closed_loop_turns_to_new_speaker(self):
        # A sits straight ahead, B 30 deg to the left. B starts talking at 3 s.
        ctl = GazeController(**FOV)
        att = AttentionSelector(**FOV)
        people = {"A": 0.0, "B": 30.0}
        dt = 0.02
        yaw_at_2_9 = None
        for i in range(1, 351):
            t = i * dt
            faces = []
            for fid in sorted(people):
                e = people[fid] - ctl.head_yaw
                if abs(e) < 44.0:
                    x = -math.tan(math.radians(e))
                    y = -math.tan(math.radians(-ctl.head_pitch)) / math.tan(math.radians(30.0))
                    faces.append((fid, x, y))
            sound = None
            if t >= 3.0:
                sound = {"yaw_err": people["B"] - ctl.head_yaw, "speech": True}
            d = att.step(dt, ctl.head_yaw, ctl.head_pitch, faces, sound)
            ctl.step(dt, d.err)
            if i == 145:
                yaw_at_2_9 = ctl.head_yaw
        self.assertAlmostEqual(yaw_at_2_9, 0.0, delta=0.5)
        self.assertEqual(d.face_id, "B")
        self.assertAlmostEqual(ctl.head_yaw, 30.0, delta=2.0)
        self.assertAlmostEqual(ctl.body_yaw, 0.0, delta=1e-9)


if __name__ == "__main__":
    unittest.main()
