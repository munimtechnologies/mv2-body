# Copyright 2026 MV2, Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Tests for the pure parts of so101_bc2 (need numpy and so101_bc; skipped where either is missing; no MuJoCo)."""

import os
import tempfile
import unittest

try:
    import numpy as np
    import so101_bc as B
    import so101_bc2 as C
except ImportError:  # the publish lane's stdlib-only test run
    np = None
    B = None
    C = None


@unittest.skipIf(np is None, "numpy / so101_bc not available")
class Pure(unittest.TestCase):
    def test_time_features(self):
        obs = np.zeros((4, 10))
        obs[:, 6] = [0.1, 0.2, 0.3, 0.4]     # cube x moves after the grasp, as in a lift
        obs[:, 7] = 0.05
        obs[:, 9] = [0.0, 0.25, 0.5, 0.75]
        f = C.time_features(obs)
        self.assertEqual(f.shape, (4, 3))
        self.assertTrue(np.allclose(f[:, 0], 0.1))      # the START cube position, held
        self.assertTrue(np.allclose(f[:, 1], 0.05))
        self.assertTrue(np.allclose(f[:, 2], [0.0, 0.25, 0.5, 0.75]))

    def test_train2_without_noise_equals_train(self):
        rng = np.random.default_rng(0)
        X, Y = rng.normal(size=(64, 3)), rng.normal(size=(64, 2))
        a, b = B.MLP((3, 8, 2), 1), B.MLP((3, 8, 2), 1)
        ha = B.train(a, X, Y, 3, 1e-2, 16, 4, X[:8], Y[:8])
        hb = C.train2(b, X, Y, 3, 1e-2, 16, 4, X[:8], Y[:8], noise_cols=2, noise_sd=0.0)
        self.assertEqual(ha, hb)
        for wa, wb in zip(a.W, b.W):
            self.assertTrue(np.array_equal(wa, wb))

    def test_noise_changes_training_but_not_the_data(self):
        rng = np.random.default_rng(0)
        X, Y = rng.normal(size=(64, 3)), rng.normal(size=(64, 2))
        X0 = X.copy()
        a, b = B.MLP((3, 8, 2), 1), B.MLP((3, 8, 2), 1)
        C.train2(a, X, Y, 3, 1e-2, 16, 4, noise_cols=2, noise_sd=0.5)
        C.train2(b, X, Y, 3, 1e-2, 16, 4)
        self.assertTrue(np.array_equal(X, X0))          # inputs are never modified in place
        self.assertFalse(all(np.array_equal(wa, wb) for wa, wb in zip(a.W, b.W)))

    def test_time_policy_holds_the_first_cube_position(self):
        class Spy:
            def __init__(self):
                self.seen = []

            def predict(self, x):
                self.seen.append(np.array(x))
                return np.zeros((1, 6))

        spy = Spy()
        nx, ny = B.Norm(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])), B.Norm(np.zeros((2, 6)) + [[0.0], [1.0]])
        pol = C.TimePolicy(spy, nx, ny)
        o0 = np.zeros(10)
        o0[6], o0[7], o0[9] = 0.2, 0.1, 0.0
        o1 = o0.copy()
        o1[6], o1[7], o1[9] = 0.9, 0.9, 0.5            # the cube has moved; the policy must not see it
        pol(o0, 0)
        pol(o1, 1)
        self.assertTrue(np.allclose(nx.inv(spy.seen[1])[0, :2], [0.2, 0.1]))
        self.assertAlmostEqual(float(nx.inv(spy.seen[1])[0, 2]), 0.5)

    def test_new_pose_seeds_differ_from_v01_seeds(self):
        self.assertNotIn(C.EVAL_SEED, (B.DEMO_SEED, B.EVAL_SEED, B.OOD_SEED))
        self.assertNotIn(C.OOD_SEED, (B.DEMO_SEED, B.EVAL_SEED, B.OOD_SEED))
        self.assertNotEqual(B.sample_poses(C.EVAL_SEED, 50, B.R_IN, B.AZ_IN),
                            B.sample_poses(B.EVAL_SEED, 50, B.R_IN, B.AZ_IN))

    def test_npz_roundtrip_and_policy_load(self):
        with tempfile.TemporaryDirectory(prefix="mv2-bc2-test-") as d:
            obs, act = np.zeros((2, 5, 10)), np.ones((2, 5, 6))
            np.savez_compressed(os.path.join(d, "demos.npz"), obs=obs, act=act, pose=np.array([[0.2, 5.0], [0.22, -5.0]]))
            demos = C.demos_from_npz(os.path.join(d, "demos.npz"))
            self.assertEqual(len(demos), 2)
            self.assertEqual(demos[1]["demo"], 1)
            self.assertAlmostEqual(demos[1]["az"], -5.0)
            model = B.MLP((10, 8, 6), 2)
            model.save(os.path.join(d, "p.npz"), x_mu=np.zeros(10), x_sd=np.ones(10), y_mu=np.zeros(6), y_sd=np.ones(6))
            pol = C.load_policy(os.path.join(d, "p.npz"))
            x = np.linspace(-1, 1, 10)
            self.assertTrue(np.allclose(pol(x, 0), model.predict(x[None, :])[0]))


if __name__ == "__main__":
    unittest.main()
