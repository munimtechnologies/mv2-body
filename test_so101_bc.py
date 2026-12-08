# Copyright 2026 MV2, Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Tests for the pure parts of so101_bc (need numpy; skipped where numpy is not installed; no MuJoCo)."""

import unittest

try:
    import numpy as np
    import so101_bc as B
except ImportError:  # the publish lane's stdlib-only test run
    np = None
    B = None


@unittest.skipIf(np is None, "numpy not installed")
class Pure(unittest.TestCase):
    def test_poses_deterministic_and_in_band(self):
        a = B.sample_poses(B.EVAL_SEED, 50, B.R_IN, B.AZ_IN)
        self.assertEqual(a, B.sample_poses(B.EVAL_SEED, 50, B.R_IN, B.AZ_IN))
        self.assertNotEqual(a, B.sample_poses(B.DEMO_SEED, 50, B.R_IN, B.AZ_IN))
        self.assertTrue(all(0.15 <= r <= 0.26 and -45 <= az <= 45 for r, az in a))
        self.assertTrue(all(0.26 <= r <= 0.30 for r, _ in B.sample_poses(B.OOD_SEED, 20, B.R_OOD, B.AZ_IN)))

    def test_split(self):
        tr, va = B.split_episodes(100, 0.1, 7)
        self.assertEqual(len(va), 10)
        self.assertEqual(sorted(tr + va), list(range(100)))
        self.assertEqual((tr, va), B.split_episodes(100, 0.1, 7))
        self.assertEqual(B.split_episodes(1, 0.1, 7), ([0], []))

    def test_episode_length(self):
        self.assertEqual(sum(int(round(p[2] / B.TICK_S)) for p in B.PHASES), 120)
        self.assertEqual(B.OPEN_TICKS, 10)

    def test_gradient_matches_finite_difference(self):
        rng = np.random.default_rng(0)
        net = B.MLP((4, 8, 8, 3), 1)
        x, y = rng.normal(size=(5, 4)), rng.normal(size=(5, 3))
        _, gW, gb = net.loss_grads(x, y)
        for arrs, grads in ((net.W, gW), (net.b, gb)):
            for k in range(len(arrs)):
                idx = (0,) * arrs[k].ndim
                old = arrs[k][idx]
                arrs[k][idx] = old + 1e-6
                lp = net.loss_grads(x, y)[0]
                arrs[k][idx] = old - 1e-6
                lm = net.loss_grads(x, y)[0]
                arrs[k][idx] = old
                num = (lp - lm) / 2e-6
                self.assertAlmostEqual(num, grads[k][idx], delta=1e-6 + 1e-4 * abs(num))

    def test_training_fits_a_linear_map(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(256, 3))
        Y = X @ rng.normal(size=(3, 2))
        net = B.MLP((3, 32, 2), 5)
        first = float(np.mean((net.predict(X) - Y) ** 2))
        hist = B.train(net, X, Y, epochs=150, lr=1e-2, batch=32, seed=1, Xv=X[:20], Yv=Y[:20])
        self.assertLess(hist[-1][0], 0.05 * first)
        self.assertIsNotNone(hist[-1][1])

    def test_norm_roundtrip(self):
        A = np.array([[1.0, 5.0], [3.0, 5.0]])
        n = B.Norm(A)
        self.assertTrue(np.allclose(n.inv(n.f(A)), A))
        self.assertTrue(np.all(np.isfinite(n.f(A))))   # a constant column does not divide by zero

    def test_nearest(self):
        demos = [{"r": 0.2, "az": 0.0, "demo": 0}, {"r": 0.2, "az": 30.0, "demo": 1}]
        self.assertEqual(B.nearest(demos, 0.21, 25.0)["demo"], 1)


if __name__ == "__main__":
    unittest.main()
