# Copyright 2026 MV2, Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Tests for bcgrade (standard library only)."""

import unittest

import bcgrade as BG


def counts(**kw):
    c = {"n_in": 50, "scripted_in": 48, "policy_in": 40, "replay_in": 30, "n_ood": 20, "policy_ood": 10,
         "scripted_ood": 18}
    c.update(kw)
    return c


class Grade(unittest.TestCase):
    def test_both_held(self):
        g = BG.grade(counts())
        self.assertTrue(g["valid"])
        self.assertEqual((g["Q1"], g["Q2"]), ("held", "held"))
        self.assertEqual(g["Q3_exploratory"], "lower out of band")   # 10/20 = 0.5 < 40/50 = 0.8

    def test_thresholds_are_inclusive(self):
        g = BG.grade(counts(policy_in=35, replay_in=35))
        self.assertEqual((g["Q1"], g["Q2"]), ("held", "held"))
        g = BG.grade(counts(policy_in=34, replay_in=35))
        self.assertEqual((g["Q1"], g["Q2"]), ("failed", "failed"))

    def test_invalid_reference(self):
        g = BG.grade(counts(scripted_in=44))
        self.assertFalse(g["valid"])
        self.assertEqual((g["Q1"], g["Q2"]), ("invalid", "invalid"))
        g = BG.grade(counts(n_in=49))
        self.assertFalse(g["valid"])

    def test_q3_not_lower_and_no_data(self):
        self.assertEqual(BG.grade(counts(policy_ood=16))["Q3_exploratory"], "not lower out of band")  # 0.8 = 0.8
        self.assertEqual(BG.grade(counts(n_ood=0, policy_ood=0))["Q3_exploratory"], "no data")

    def test_wilson(self):
        lo, hi = BG.wilson(40, 50)
        self.assertTrue(0.66 < lo < 0.68 and 0.88 < hi < 0.90)   # 0.8 with n = 50: about 0.670-0.888
        self.assertEqual(BG.wilson(0, 0), (0.0, 1.0))
        self.assertEqual(BG.wilson(0, 20)[0], 0.0)
        self.assertEqual(BG.rate(5, 0)["rate"], None)


if __name__ == "__main__":
    unittest.main()
