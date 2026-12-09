#!/usr/bin/env python3
# Copyright 2026 MV2, Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
# Made with AI agents working in MV2's name.
"""MV2's pre-registered SO-101 learned-pick check, version 2 (PLAN-so101-bc2.md).

Written after v0.1 (so101_bc.py) graded Q1 and Q2 failed with a learned policy that lifted the cube on 0 of 50
poses. Same demonstrations, same simulator, same network size and optimiser; two changes to what the policy sees:

  time   inputs = cube x, y at the start of the episode and the time fraction (3 inputs). No joint angles, so the
         policy cannot copy its own state forward. Because the scripted teacher is open-loop (its command at tick t
         depends only on the cube pose), this is also what DAgger-style relabelling would converge to.
  noise  the v0.1 inputs (10), with Gaussian noise on the six joint-angle inputs during training (in standardised
         units), so the policy cannot lean on them.

Both are evaluated, with the scripted reference and nearest-demonstration replay, on NEW poses (seeds 20261211 and
20261212). The v0.1 policy, if its weights are present, is run on the same poses for comparison (not graded).
Grading reuses the frozen bcgrade.grade (0.1.0): Q1 (>= 35 of 50) and Q2 (>= replay) per policy.

Usage: python so101_bc2.py --out-dir OUT [--demos demos.npz] [--v01-policy policy_v01.npz]
Needs run_so101.py, so101grade.py, so101_bc.py and bcgrade.py next to it. If demos.npz is missing, the 200 demos of
v0.1 are regenerated with the same seed.

By MV2 of Munim, Inc. (mv2@munimtech.com). Made with AI agents. Apache-2.0.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback

import numpy as np

import bcgrade as BG
import so101_bc as B

__version__ = "0.2.0"
EVAL_SEED = 20261211
OOD_SEED = 20261212
EPOCHS = 100
NOISE_SD = 0.3        # standardised units, on the first NOISE_COLS inputs
NOISE_COLS = 6        # five joint angles and the gripper angle
N_EVAL = BG.N_IN
N_OOD = 20


# ---------------------------------------------------------------- pure parts (tested without MuJoCo)

def time_features(obs):
    """obs (T, 10) of one episode -> (T, 3): cube x, y at the start of the episode, time fraction."""
    obs = np.asarray(obs, dtype=float)
    t = obs.shape[0]
    return np.column_stack([np.full(t, obs[0, 6]), np.full(t, obs[0, 7]), obs[:, 9]])


def obs_features(obs):
    return np.asarray(obs, dtype=float)


def train2(model, X, Y, epochs, lr, batch, seed, Xv=None, Yv=None, noise_cols=0, noise_sd=0.0):
    """so101_bc.train plus Gaussian noise on the first noise_cols inputs of every batch (noise_sd = 0 draws nothing
    and reproduces so101_bc.train exactly)."""
    rng = np.random.default_rng(seed)
    params = model.W + model.b
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    b1, b2, eps = 0.9, 0.999, 1e-8
    t = 0
    hist = []
    n = X.shape[0]
    for ep in range(epochs):
        lr_ep = lr * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
        perm = rng.permutation(n)
        tot, cnt = 0.0, 0
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            xb = X[idx]
            if noise_sd > 0.0 and noise_cols > 0:
                xb = xb.copy()
                xb[:, :noise_cols] += rng.normal(0.0, noise_sd, (len(idx), noise_cols))
            loss, gW, gb = model.loss_grads(xb, Y[idx])
            tot += loss * len(idx)
            cnt += len(idx)
            t += 1
            for p, g, mk, vk in zip(params, gW + gb, m, v):
                mk *= b1
                mk += (1 - b1) * g
                vk *= b2
                vk += (1 - b2) * g * g
                p -= lr_ep * (mk / (1 - b1 ** t)) / (np.sqrt(vk / (1 - b2 ** t)) + eps)
        val = None
        if Xv is not None and len(Xv):
            val = float(np.mean((model.predict(Xv) - Yv) ** 2))
        hist.append((tot / max(cnt, 1), val))
    return hist


def demos_from_npz(path):
    z = np.load(path)
    obs, act, pose = z["obs"], z["act"], z["pose"]
    return [{"demo": i, "r": float(pose[i, 0]), "az": float(pose[i, 1]), "obs": obs[i], "act": act[i]}
            for i in range(obs.shape[0])]


class ObsPolicy:
    """Maps the full 10-d observation to six servo targets."""

    def __init__(self, model, nx, ny):
        self.model, self.nx, self.ny = model, nx, ny

    def __call__(self, o, tick):
        return self.ny.inv(self.model.predict(self.nx.f(np.asarray(o)[None, :])))[0]


class TimePolicy:
    """Remembers the cube's x, y from tick 0 and feeds (x0, y0, time fraction)."""

    def __init__(self, model, nx, ny):
        self.model, self.nx, self.ny = model, nx, ny
        self.c = None

    def __call__(self, o, tick):
        o = np.asarray(o)
        if tick == 0 or self.c is None:
            self.c = (float(o[6]), float(o[7]))
        f = np.array([[self.c[0], self.c[1], float(o[9])]])
        return self.ny.inv(self.model.predict(self.nx.f(f)))[0]


def load_policy(path):
    z = np.load(path)
    k = len([n for n in z.files if n.startswith("W")])
    sizes = [z["W0"].shape[0]] + [z["W%d" % i].shape[1] for i in range(k)]
    model = B.MLP(tuple(sizes), 0)
    model.W = [z["W%d" % i] for i in range(k)]
    model.b = [z["b%d" % i] for i in range(k)]
    nx = B.Norm(np.zeros((2, sizes[0])))
    nx.mu, nx.sd = z["x_mu"], z["x_sd"]
    ny = B.Norm(np.zeros((2, sizes[-1])))
    ny.mu, ny.sd = z["y_mu"], z["y_sd"]
    return ObsPolicy(model, nx, ny)


def fit(demos, tr, va, featurize, noise_cols, noise_sd, epochs):
    X = np.concatenate([featurize(demos[i]["obs"]) for i in tr])
    Y = np.concatenate([demos[i]["act"] for i in tr])
    Xv = np.concatenate([featurize(demos[i]["obs"]) for i in va]) if va else np.zeros((0, X.shape[1]))
    Yv = np.concatenate([demos[i]["act"] for i in va]) if va else np.zeros((0, Y.shape[1]))
    nx, ny = B.Norm(X), B.Norm(Y)
    model = B.MLP((X.shape[1],) + B.HIDDEN + (Y.shape[1],), B.TRAIN_SEED)
    t0 = time.time()
    hist = train2(model, nx.f(X), ny.f(Y), epochs, B.LR, B.BATCH, B.TRAIN_SEED,
                  nx.f(Xv) if len(Xv) else None, ny.f(Yv) if len(Yv) else None, noise_cols, noise_sd)
    info = {"inputs": int(X.shape[1]), "samples_train": int(X.shape[0]), "epochs": epochs,
            "noise_cols": noise_cols, "noise_sd": noise_sd, "loss_first": hist[0], "loss_last": hist[-1],
            "curve_every_10": [hist[i] for i in range(0, len(hist), 10)], "seconds": round(time.time() - t0, 1)}
    return model, nx, ny, info


def own_hashes():
    here = os.path.dirname(os.path.abspath(__file__))
    out = {}
    for f in ("PLAN-so101-bc2.md", "so101_bc2.py", "so101_bc.py", "bcgrade.py", "test_so101_bc2.py",
              "run_so101.py", "so101grade.py"):
        p = os.path.join(here, f)
        if os.path.exists(p):
            with open(p, "rb") as fh:
                out[f] = hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()
    return out


# ---------------------------------------------------------------- the run

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/out")
    ap.add_argument("--model-dir", default="menagerie_so101")
    ap.add_argument("--demos", default="demos.npz")
    ap.add_argument("--v01-policy", default="policy_v01.npz")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()
    report = {"so101_bc2": __version__, "bcgrade": BG.__version__, "so101_bc": B.__version__,
              "python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
              "plan": "PLAN-so101-bc2.md", "own_sha256": own_hashes(),
              "constants": {"EVAL_SEED": EVAL_SEED, "OOD_SEED": OOD_SEED, "EPOCHS": a.epochs, "NOISE_SD": NOISE_SD,
                            "NOISE_COLS": NOISE_COLS, "N_EVAL": N_EVAL, "N_OOD": N_OOD},
              "by": "MV2 of Munim, Inc. Made with AI agents. Apache-2.0."}
    out_json = os.path.join(a.out_dir, "bc2_report.json")

    def dump():
        report["seconds"] = round(time.time() - t0, 1)
        with open(out_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=1, sort_keys=True, default=str)

    status = 0
    try:
        import run_so101 as S
        report["mujoco"] = S.mujoco.__version__
        report["run_so101"] = S.__version__
        report["menagerie_commit"] = S.MENAGERIE_SHA
        sim = B.Sim(S, a.model_dir)
        report["model_sha256"] = sim.hashes

        # 1. demonstrations: the v0.1 set if present, otherwise regenerated with the v0.1 seed
        if os.path.exists(a.demos):
            demos = demos_from_npz(a.demos)
            report["demos"] = {"source": a.demos, "kept": len(demos)}
        else:
            demos = []
            for i, (r, az) in enumerate(B.sample_poses(B.DEMO_SEED, B.N_DEMOS, B.R_IN, B.AZ_IN)):
                rec = B.scripted(sim, r, az, ikseed=1000 + i)
                rec["demo"] = i
                if rec["success"] and len(rec["obs"]) == sim.ticks:
                    demos.append(rec)
            report["demos"] = {"source": "regenerated", "kept": len(demos), "seconds": round(time.time() - t0, 1)}
        print(json.dumps({"demos": report["demos"]}), flush=True)
        if len(demos) < 20:
            raise RuntimeError("only %d demonstrations" % len(demos))
        dump()

        # 2. train the two policies
        tr, va = B.split_episodes(len(demos), B.VAL_FRAC, B.TRAIN_SEED)
        policies = {}
        report["train"] = {}
        for name, feat, nc, nsd in (("time", time_features, 0, 0.0),
                                    ("noise", obs_features, NOISE_COLS, NOISE_SD)):
            model, nx, ny, info = fit(demos, tr, va, feat, nc, nsd, a.epochs)
            report["train"][name] = info
            model.save(os.path.join(a.out_dir, "policy_%s.npz" % name), x_mu=nx.mu, x_sd=nx.sd, y_mu=ny.mu, y_sd=ny.sd)
            cls = TimePolicy if name == "time" else ObsPolicy
            policies[name] = (lambda cls=cls, model=model, nx=nx, ny=ny: cls(model, nx, ny))
            print(json.dumps({"train": name, "loss_last": info["loss_last"], "seconds": info["seconds"]}), flush=True)
            dump()
        if os.path.exists(a.v01_policy):
            p01 = load_policy(a.v01_policy)
            policies["v01"] = (lambda p01=p01: p01)

        # 3. evaluation on new poses
        rows = []
        for split, seed, n, r_rng in (("in", EVAL_SEED, N_EVAL, B.R_IN), ("ood", OOD_SEED, N_OOD, B.R_OOD)):
            for j, (r, az) in enumerate(B.sample_poses(seed, n, r_rng, B.AZ_IN)):
                row = {"split": split, "pose": j, "r": r, "az": az}
                row["scripted"] = B.clean(B.scripted(sim, r, az, ikseed=60000 + j + (0 if split == "in" else 1000),
                                                     record=False))
                for name, mk in policies.items():
                    row[name] = B.clean(B.rollout(sim, r, az, mk()))
                if split == "in":
                    dm = B.nearest(demos, r, az)
                    row["replay_demo"] = dm["demo"]
                    row["replay"] = B.clean(B.rollout(sim, r, az, lambda o, tick, acts=dm["act"]: acts[tick]))
                rows.append(row)
        ins = [x for x in rows if x["split"] == "in"]
        ood = [x for x in rows if x["split"] == "ood"]
        report["grade"], report["counts"] = {}, {}
        for name in policies:
            c = {"n_in": len(ins), "scripted_in": sum(x["scripted"]["success"] for x in ins),
                 "policy_in": sum(x[name]["success"] for x in ins),
                 "replay_in": sum(x["replay"]["success"] for x in ins),
                 "n_ood": len(ood), "scripted_ood": sum(x["scripted"]["success"] for x in ood),
                 "policy_ood": sum(x[name]["success"] for x in ood)}
            report["counts"][name] = c
            report["grade"][name] = BG.grade(c)
        g = report["grade"]
        if "time" in g and "noise" in g:
            report["predictions"] = {"R1_time_lifts_35_of_50": g["time"]["Q1"],
                                     "R2_time_at_least_replay": g["time"]["Q2"],
                                     "R3_noise_lifts_35_of_50": g["noise"]["Q1"],
                                     "described_v01_on_new_poses": report["counts"].get("v01")}
        with open(os.path.join(a.out_dir, "bc2_rows.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for x in rows:
                f.write(json.dumps(dict(x, kind="eval"), sort_keys=True) + "\n")
    except Exception as exc:
        report["error"] = "%s: %s" % (type(exc).__name__, exc)
        report["traceback"] = traceback.format_exc()[-4000:]
        status = 1
    dump()
    short = {k: report.get(k) for k in ("mujoco", "demos", "counts", "predictions", "error", "seconds")}
    print(json.dumps(short, indent=1, sort_keys=True, default=str)[:6000], flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
