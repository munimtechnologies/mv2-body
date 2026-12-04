"""Tests for so101grade.py. Expected values worked out by hand. Apache-2.0, MV2 of Munim, Inc."""
import math
import unittest

import so101grade as G


def rows(reached_fn=None, pen_fn=None, track_fn=None):
    out = []
    for i, (h, r, a) in enumerate(G.grid()):
        reached = True if reached_fn is None else reached_fn(i, h, r, a)
        out.append({
            "h": h, "r": r, "az": a,
            "reached": reached,
            "ik_err_m": 0.0003 if reached else 0.05,
            "penetration_m": 0.0 if pen_fn is None else pen_fn(i, h, r, a),
            "track_err_m": 0.004 if track_fn is None else track_fn(i, h, r, a),
        })
    return out


class GridTests(unittest.TestCase):
    def test_sizes(self):
        g = G.grid()
        self.assertEqual(len(g), 196)                      # 4 x 7 x 7
        core = [t for t in g if G.in_core({"r": t[1]})]
        self.assertEqual(len(core), 112)                   # 4 x 4 x 7

    def test_wilson(self):
        lo, hi = G.wilson(0, 36)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.0964, places=3)       # same as study 1's 0-9.6%
        self.assertEqual(G.wilson(0, 0), (0.0, 0.0))
        lo, hi = G.wilson(10, 10)
        self.assertEqual(hi, 1.0)
        self.assertAlmostEqual(lo, 0.7225, places=3)       # 1 / (1 + 3.8416/10) = 0.72246


class GradeTests(unittest.TestCase):
    def test_all_good(self):
        g = G.grade(rows())
        self.assertEqual(g["core_targets"], 112)
        self.assertEqual(g["P1"]["verdict"], "held")
        self.assertEqual(g["P2"]["verdict"], "held")
        self.assertEqual(g["P3"]["verdict"], "held")
        self.assertAlmostEqual(g["P3"]["median_mm"], 4.0)

    def _core_index(self):
        return [i for i, t in enumerate(G.grid()) if G.in_core({"r": t[1]})]

    def test_p1_boundary(self):
        core = self._core_index()
        miss22, miss23 = set(core[:22]), set(core[:23])
        g = G.grade(rows(lambda i, *a: i not in miss22))   # 90 / 112 = 0.8036
        self.assertEqual(g["P1"]["verdict"], "held")
        g = G.grade(rows(lambda i, *a: i not in miss23))   # 89 / 112 = 0.7946
        self.assertEqual(g["P1"]["verdict"], "failed")

    def test_reached_needs_small_error(self):
        rs = rows()
        for r in rs:
            r["ik_err_m"] = 0.006                          # flag says reached, error says no
        g = G.grade(rs)
        self.assertEqual(g["core_reached"], 0)
        self.assertEqual(g["P1"]["verdict"], "failed")
        self.assertEqual(g["P2"]["verdict"], "too few")
        self.assertEqual(g["P3"]["verdict"], "too few")

    def test_p2_boundary(self):
        core = self._core_index()
        pen33, pen34 = set(core[:33]), set(core[:34])
        g = G.grade(rows(pen_fn=lambda i, *a: 0.002 if i in pen33 else 0.0))   # 79 / 112 = 0.705
        self.assertEqual(g["P2"]["verdict"], "held")
        g = G.grade(rows(pen_fn=lambda i, *a: 0.002 if i in pen34 else 0.0))   # 78 / 112 = 0.696
        self.assertEqual(g["P2"]["verdict"], "failed")

    def test_p3_median_and_nan(self):
        g = G.grade(rows(track_fn=lambda i, h, r, a: 0.012))
        self.assertEqual(g["P3"]["verdict"], "failed")
        self.assertAlmostEqual(g["P3"]["median_mm"], 12.0)
        g = G.grade(rows(track_fn=lambda i, h, r, a: float("nan")))
        self.assertEqual(g["P3"]["verdict"], "too few")

    def test_describe(self):
        d = G.describe(rows(lambda i, h, r, a: r <= 0.30))
        self.assertEqual(d["max_reached_radius_at_az0_by_height"]["0.05"], 0.30)
        self.assertEqual(d["reached_by_radius"]["0.40"], {"reached": 0, "of": 28})
        self.assertEqual(d["reached_by_radius"]["0.10"], {"reached": 28, "of": 28})
        self.assertAlmostEqual(d["median_track_mm_core_by_height"]["0.10"], 4.0)

    def test_pick_summary(self):
        s = G.pick_summary([{"success": True}] * 3 + [{"success": False}] * 17)
        self.assertEqual((s["trials"], s["successes"]), (20, 3))
        self.assertTrue(0.04 < s["wilson95"][0] < 0.06)    # Wilson low for 3/20 is 0.0524
        self.assertTrue(math.isclose(G.pick_summary([])["wilson95"][1], 0.0))


if __name__ == "__main__":
    unittest.main()
