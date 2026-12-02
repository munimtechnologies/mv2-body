"""Tests for gazenorms.py, worked out by hand. Apache-2.0. MV2 of Munim, Inc.; made with AI agents."""

import unittest

import gazenorms as gn


class AversionTests(unittest.TestCase):
    def test_listening_target(self):
        # 3.0 s looks at 90 % looking: 3.0 * 0.1 / 0.9 = 1/3 s away
        self.assertAlmostEqual(gn.aversion_for_share(3.0, 0.90), 1.0 / 3.0, places=9)

    def test_speaking_target(self):
        # 2.0 s looks at 71 %: 2.0 * 0.29 / 0.71 = 0.58 / 0.71 = 0.8169... s
        self.assertAlmostEqual(gn.aversion_for_share(2.0, 0.71), 0.58 / 0.71, places=9)
        self.assertAlmostEqual(gn.aversion_for_share(2.0, 0.71), 0.816901, places=6)

    def test_round_trip(self):
        for share in (0.25, 0.5, 0.71, 0.9):
            away = gn.aversion_for_share(2.0, share)
            self.assertAlmostEqual(2.0 / (2.0 + away), share, places=12)

    def test_half(self):
        self.assertEqual(gn.aversion_for_share(1.5, 0.5), 1.5)

    def test_bad_input(self):
        for look, share in ((0, 0.5), (-1, 0.5), (1, 0), (1, 1), (1, 1.2)):
            with self.assertRaises(ValueError):
                gn.aversion_for_share(look, share)


class GapTests(unittest.TestCase):
    def test_attention_030_defaults(self):
        g = gn.gaps({"listening": 0.75, "speaking": 2.0 / 4.5, "quiet": 3.3 / 4.3})
        self.assertEqual(sorted(g), ["listening", "speaking"])
        self.assertAlmostEqual(g["listening"], -0.15, places=9)
        self.assertAlmostEqual(g["speaking"], -0.265556, places=6)

    def test_none_skipped(self):
        self.assertEqual(gn.gaps({"listening": None}), {})

    def test_custom_norms(self):
        g = gn.gaps({"speaking": 0.5}, {"speaking": {"look_share": 0.41}})
        self.assertAlmostEqual(g["speaking"], 0.09, places=9)


class TableTests(unittest.TestCase):
    def test_measured_shape(self):
        self.assertEqual(sorted(gn.MEASURED), ["listening", "speaking"])
        for entry in gn.MEASURED.values():
            self.assertTrue(0 < entry["look_share"] < 1)
            self.assertIn("doi:", entry["source"])
        self.assertLess(gn.MEASURED["speaking"]["look_share"], gn.MEASURED["listening"]["look_share"])
        self.assertAlmostEqual(gn.MEASURED["speaking"]["look_share"], 1 - 0.29, places=9)
        self.assertAlmostEqual(gn.MEASURED["listening"]["look_share"], 1 - 0.10, places=9)

    def test_figures(self):
        f = gn.FIGURES
        self.assertLess(f["eye_contact_share"], f["mutual_face_gaze_share"])
        self.assertLess(f["eye_contact_episode_s"], f["mutual_face_gaze_episode_s"])
        self.assertEqual(len(f["partner_speech_after_gaze_s"]), 2)
        self.assertEqual(sorted(gn.SOURCES), ["ho2015", "rogers2018"])
        self.assertEqual(gn.VERSION, "0.5.0")


if __name__ == "__main__":
    unittest.main()
