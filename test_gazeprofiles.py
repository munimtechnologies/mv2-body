"""Tests for gazeprofiles.py, worked out by hand. Apache-2.0. MV2 of Munim, Inc.; made with AI agents."""

import unittest

import gazenorms
import gazeprofiles as gp
from attention import AttentionSelector
from gazestats import simulate_conversation, summarise


class ConstantsTests(unittest.TestCase):
    def test_version(self):
        self.assertEqual(gp.VERSION, "0.6.0")

    def test_ho_lag(self):
        # (0.780 + 0.736) / 2 = 1.516 / 2 = 0.758
        self.assertEqual(gp.HO_SPEAKING_LAG_S, 0.758)

    def test_classic_is_attention_default(self):
        a = AttentionSelector()
        for key in gp.TIMING_KEYS:
            self.assertEqual(getattr(a, key), gp.CLASSIC[key], key)
        self.assertEqual(sorted(gp.CLASSIC), sorted(gp.TIMING_KEYS))

    def test_measured_values(self):
        # listening: 3.0 s looks would need 3.0 * 0.1 / 0.9 = 0.333 s glances < 0.5,
        #   so glance 0.5 and look 0.5 * 0.9 / 0.1 = 4.5
        # speaking: glance 0.758, look 0.758 * 0.71 / 0.29 = 0.53818 / 0.29 = 1.85579 -> 1.856
        self.assertEqual(gp.PROFILES["measured"], {
            "listen_gaze_s": 4.5,
            "aversion_s": 0.5,
            "mutual_gaze_s": 4.5,
            "speak_gaze_s": 1.856,
            "speak_aversion_s": 0.758,
        })
        self.assertEqual(sorted(gp.PROFILES), ["classic", "measured"])


class TimingTests(unittest.TestCase):
    def test_floor_applies(self):
        look, glance = gp.timing_for_share(0.90, 3.0)
        self.assertAlmostEqual(look, 4.5, places=9)
        self.assertEqual(glance, 0.5)

    def test_floor_not_needed(self):
        # 2.0 * 0.29 / 0.71 = 0.816901 >= 0.5, look kept
        look, glance = gp.timing_for_share(0.71, 2.0)
        self.assertEqual(look, 2.0)
        self.assertAlmostEqual(glance, 0.816901, places=6)

    def test_no_floor(self):
        look, glance = gp.timing_for_share(0.90, 3.0, min_glance_s=0.0)
        self.assertEqual(look, 3.0)
        self.assertAlmostEqual(glance, 1.0 / 3.0, places=9)

    def test_half_share(self):
        # glance 0.2 < 0.5 -> glance 0.5, look 0.5 * 0.5 / 0.5 = 0.5
        look, glance = gp.timing_for_share(0.5, 0.2)
        self.assertAlmostEqual(look, 0.5, places=12)
        self.assertEqual(glance, 0.5)

    def test_look_for_glance(self):
        self.assertAlmostEqual(gp.look_for_glance(0.5, 0.9), 4.5, places=9)
        self.assertAlmostEqual(gp.look_for_glance(1.0, 0.75), 3.0, places=9)
        for glance, share in ((0, 0.5), (-1, 0.5), (1, 0), (1, 1)):
            with self.assertRaises(ValueError):
                gp.look_for_glance(glance, share)
        with self.assertRaises(ValueError):
            gp.timing_for_share(0.5, 1.0, min_glance_s=-0.1)

    def test_round_trip(self):
        # amplitude sqrt(12^2 + 6^2) = sqrt(180) = 13.416408 deg
        # speed-limited: 1.875 * 13.4164079 / 180 = 0.13975425 s each way -> 0.2795085 s
        self.assertAlmostEqual(gp.glance_round_trip_s(), 0.2795085, places=7)
        # no speed limit: main sequence 2 * (2.2 * 13.416408 + 21) / 1000 = 0.101032 s
        self.assertAlmostEqual(gp.glance_round_trip_s(max_speed_dps=None), 0.101032, places=6)
        self.assertLess(gp.glance_round_trip_s(), gp.MIN_GLANCE_S)
        # 0.333 s glances at 3.0 s looks would leave about 0.054 s still
        self.assertLess(1.0 / 3.0 - gp.glance_round_trip_s(), 0.06)


class ShareTests(unittest.TestCase):
    def test_classic(self):
        s = gp.shares("classic")
        self.assertAlmostEqual(s["listening"], 0.75, places=12)
        self.assertAlmostEqual(s["quiet"], 3.3 / 4.3, places=12)
        self.assertAlmostEqual(s["speaking"], 2.0 / 4.5, places=12)

    def test_measured(self):
        s = gp.shares("measured")
        self.assertAlmostEqual(s["listening"], 0.9, places=12)
        self.assertAlmostEqual(s["quiet"], 0.9, places=12)
        # 1.856 / 2.614 = 0.710023
        self.assertAlmostEqual(s["speaking"], 0.710023, places=6)

    def test_gaps_to_eye_tracker_figures(self):
        g = gazenorms.gaps(gp.shares("measured"))
        self.assertEqual(sorted(g), ["listening", "speaking"])
        for cond in g:
            self.assertLess(abs(g[cond]), 0.001, cond)
        g = gazenorms.gaps(gp.shares("classic"))
        self.assertAlmostEqual(g["listening"], -0.15, places=9)

    def test_dict_input(self):
        s = gp.shares({"listen_gaze_s": 1.0, "aversion_s": 1.0, "mutual_gaze_s": 3.0,
                       "speak_gaze_s": 1.0, "speak_aversion_s": 3.0})
        self.assertEqual(s, {"listening": 0.5, "quiet": 0.75, "speaking": 0.25})


class SelectorTests(unittest.TestCase):
    def test_make(self):
        a = gp.make_selector("measured")
        self.assertEqual(a.listen_gaze_s, 4.5)
        self.assertEqual(a.speak_aversion_s, 0.758)
        b = gp.make_selector("measured", aversion_s=0.6, seed=3)
        self.assertEqual(b.aversion_s, 0.6)
        self.assertEqual(b.listen_gaze_s, 4.5)
        c = gp.make_selector()
        self.assertEqual(c.listen_gaze_s, 3.0)
        with self.assertRaises(ValueError):
            gp.make_selector("dramatic")

    def test_profiles_not_shared(self):
        gp.make_selector("classic", aversion_s=9.0)
        self.assertEqual(gp.PROFILES["classic"]["aversion_s"], 1.0)


class SimulationTests(unittest.TestCase):
    """Scripted scenes at dt = 0.25 s; every step counted by hand."""

    def test_measured_listening(self):
        # 18 face steps (contact reaches 4.5), then 2 glance steps (until t + 0.5): 20-step cycle
        s = summarise(simulate_conversation([("partner", 20.0)], dt=0.25,
                                            selector=gp.make_selector("measured")))
        L = s["listening"]
        self.assertEqual(L["seconds"], 20.0)
        self.assertAlmostEqual(L["look_share"], 0.9, places=12)
        self.assertEqual(L["look_bouts"], 4)
        self.assertEqual(L["away_bouts"], 4)
        self.assertAlmostEqual(L["mean_look_s"], 4.5, places=12)
        self.assertAlmostEqual(L["mean_away_s"], 0.5, places=12)

    def test_classic_listening(self):
        # 12 face steps, 4 glance steps: 16-step cycle, 5 cycles in 80 steps
        s = summarise(simulate_conversation([("partner", 20.0)], dt=0.25,
                                            selector=gp.make_selector("classic")))
        L = s["listening"]
        self.assertAlmostEqual(L["look_share"], 0.75, places=12)
        self.assertEqual(L["look_bouts"], 5)
        self.assertAlmostEqual(L["mean_look_s"], 3.0, places=12)
        self.assertAlmostEqual(L["mean_away_s"], 1.0, places=12)

    def test_measured_speaking_is_quantised(self):
        # starts with a glance: steps at t = 0.25, 0.5, 0.75, 1.0 (< 1.008), back at 1.25;
        # looks need contact >= 1.856, i.e. 8 steps = 2.0 s; then 4 glance steps again.
        # 36 steps = 3 x (4 away + 8 look): 2.0 s looks, 1.0 s glances, share 2/3 not 0.71
        s = summarise(simulate_conversation([("self", 9.0)], dt=0.25,
                                            selector=gp.make_selector("measured")))
        S = s["speaking"]
        self.assertEqual(S["seconds"], 9.0)
        self.assertAlmostEqual(S["look_share"], 2.0 / 3.0, places=12)
        self.assertEqual(S["look_bouts"], 3)
        self.assertEqual(S["away_bouts"], 3)
        self.assertAlmostEqual(S["mean_look_s"], 2.0, places=12)
        self.assertAlmostEqual(S["mean_away_s"], 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
