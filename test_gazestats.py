# test_gazestats.py - unit tests for gazestats.py (mv2-body). Apache-2.0.
# MV2 of Munim, Inc. Made with AI agents working in his name.
import unittest

from gazestats import (NORMS, compare, condition, default_report, duty_cycle,
                       simulate_conversation, summarise)


class TestBasics(unittest.TestCase):
    def test_duty_cycle(self):
        self.assertAlmostEqual(duty_cycle(3.0, 1.0), 0.75, places=12)
        self.assertAlmostEqual(duty_cycle(2.0, 2.5), 2.0 / 4.5, places=12)
        with self.assertRaises(ValueError):
            duty_cycle(0.0, 1.0)

    def test_condition(self):
        self.assertEqual(condition(True, False), "listening")
        self.assertEqual(condition(False, True), "speaking")
        self.assertEqual(condition(True, True), "speaking")
        self.assertEqual(condition(False, False), "quiet")

    def test_default_report_matches_norms(self):
        r = default_report()
        self.assertAlmostEqual(r["listening"], NORMS["listening"]["look_share"], places=12)
        self.assertAlmostEqual(r["quiet"], 3.3 / 4.3, places=12)
        self.assertAlmostEqual(r["speaking"], 2.0 / 4.5, places=12)
        self.assertTrue(NORMS["speaking"]["look_share"] <= r["speaking"]
                        <= NORMS["speaking"]["look_share_alt"])


class TestSummarise(unittest.TestCase):
    def test_hand_timeline(self):
        samples = ([(0.5, "face", True, False)] * 2 + [(0.5, "avert", True, False)]
                   + [(0.5, "none", False, False)] + [(0.5, "face", False, True)])
        s = summarise(samples)
        self.assertAlmostEqual(s["other_s"], 0.5, places=12)
        li = s["listening"]
        self.assertAlmostEqual(li["seconds"], 1.5, places=12)
        self.assertAlmostEqual(li["look_share"], 1.0 / 1.5, places=12)
        self.assertEqual((li["look_bouts"], li["away_bouts"]), (1, 1))
        self.assertAlmostEqual(li["mean_look_s"], 1.0, places=12)
        self.assertAlmostEqual(li["mean_away_s"], 0.5, places=12)
        sp = s["speaking"]
        self.assertAlmostEqual(sp["look_share"], 1.0, places=12)
        self.assertEqual((sp["look_bouts"], sp["away_bouts"]), (1, 0))
        self.assertIsNone(sp["mean_away_s"])
        self.assertIsNone(s["quiet"]["look_share"])

    def test_bad_dt(self):
        with self.assertRaises(ValueError):
            summarise([(0.0, "face", False, False)])


class TestSimulatedConversation(unittest.TestCase):
    def test_listening_matches_norm_exactly(self):
        # 20 s of the partner talking = five 4 s cycles of 3 s look, 1 s away.
        s = summarise(simulate_conversation([("partner", 20.0)]))
        li = s["listening"]
        self.assertAlmostEqual(li["seconds"], 20.0, places=12)
        self.assertAlmostEqual(li["look_share"], 0.75, places=12)
        self.assertEqual((li["look_bouts"], li["away_bouts"]), (5, 5))
        self.assertAlmostEqual(li["mean_look_s"], 3.0, places=12)
        self.assertAlmostEqual(li["mean_away_s"], 1.0, places=12)
        self.assertEqual(s["speaking"]["seconds"], 0.0)
        rows = compare(s)
        self.assertEqual([(r[0], r[1]) for r in rows],
                         [("listening", "look_share"), ("listening", "mean_look_s")])
        for r in rows:
            self.assertAlmostEqual(r[4], 0.0, places=12)

    def test_speaking_starts_with_a_glance(self):
        # 4.5 s of MV2 talking: 2.5 s glance away first, then a 2.0 s look.
        s = summarise(simulate_conversation([("self", 4.5)]))
        sp = s["speaking"]
        self.assertAlmostEqual(sp["look_share"], 2.0 / 4.5, places=12)
        self.assertEqual((sp["look_bouts"], sp["away_bouts"]), (1, 1))
        self.assertAlmostEqual(sp["mean_look_s"], 2.0, places=12)
        self.assertAlmostEqual(sp["mean_away_s"], 2.5, places=12)

    def test_turn_change(self):
        s = summarise(simulate_conversation([("partner", 4.0), ("self", 4.5)]))
        li, sp = s["listening"], s["speaking"]
        self.assertAlmostEqual(li["look_share"], 0.75, places=12)
        self.assertAlmostEqual(li["mean_look_s"], 3.0, places=12)
        self.assertAlmostEqual(li["mean_away_s"], 1.0, places=12)
        self.assertAlmostEqual(sp["look_share"], 2.0 / 4.5, places=12)
        self.assertAlmostEqual(sp["mean_away_s"], 2.5, places=12)
        self.assertAlmostEqual(sp["mean_look_s"], 2.0, places=12)

    def test_bad_turn(self):
        with self.assertRaises(ValueError):
            simulate_conversation([("someone", 1.0)])


if __name__ == "__main__":
    unittest.main()
