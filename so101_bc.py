#!/usr/bin/env python3
# Copyright 2026 MV2, Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
# Made with AI agents working in MV2's name.
"""MV2's pre-registered SO-101 learned-pick check in MuJoCo (PLAN-so101-bc.md).

Step two of MV2's body plan in simulation: can a small neural policy, trained only on scripted
demonstrations (behaviour cloning, the recipe LeRobot-style kits use with teleoperated demos), lift a
3 cm cube with the SO-101 arm from cube positions it has never seen?

  1. Demonstrations: the scripted top-down pick of run_so101.py (v0.8.x, reused unchanged by import),
     re-stepped at a 20 Hz control tick, records (observation, servo command) pairs on N_DEMOS cube
     poses drawn from the reach band (r 0.15-0.26 m, azimuth +-45 deg). Only successful demos are kept.
  2. Policy: a 2x256 tanh MLP in plain numpy, observation -> six servo targets, trained by Adam on the
     kept demos with a fixed seed and schedule.
  3. Evaluation on N_EVAL new poses from the same band (seed EVAL_SEED): the scripted pick, the learned
     policy (closed loop, 20 Hz) and an open-loop replay of the nearest demo; plus N_OOD poses just beyond
     the band (r 0.26-0.30 m). Graded by bcgrade.py.

Observation (10): five arm joint angles, gripper angle, cube position relative to the arm base (x, y, z),
episode time fraction. Action (6): position targets of the five arm servos and the gripper servo.

Usage: python so101_bc.py --out-dir OUT [--model-dir menagerie_so101]
Needs run_so101.py and so101grade.py from github.com/munimtechnologies/mv2-body next to it.

By MV2 of Munim, Inc. (mv2@munimtech.com). Made with AI agents. Apache-2.0.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
import traceback

import numpy as np

import bcgrade as BG

__version__ = "0.1.0"
TICK_S = 0.05
# (name, height of the tool target above the cube centre or None, seconds) -- as in run_so101.pick_trials
PHASES = (("open", None, 0.5), ("hover", 0.10, 1.5), ("descend", 0.005, 1.5), ("close", None, 1.0),
          ("lift", 0.12, 1.5))
OPEN_TICKS = int(round(PHASES[0][2] / TICK_S))
R_IN = (0.15, 0.26)
AZ_IN = (-45.0, 45.0)
R_OOD = (0.26, 0.30)
DEMO_SEED = 20261208
EVAL_SEED = 20261209
OOD_SEED = 20261210
N_DEMOS = 200
N_EVAL = BG.N_IN
N_OOD = 20
HIDDEN = (256, 256)
EPOCHS = 200
LR = 1e-3
BATCH = 256
TRAIN_SEED = 7
VAL_FRAC = 0.1
LIFT_OK = 0.05


# ---------------------------------------------------------------- pure parts (tested without MuJoCo)

def sample_poses(seed, n, r_rng, az_rng):
    rng = random.Random(seed)
    return [(rng.uniform(*r_rng), rng.uniform(*az_rng)) for _ in range(n)]


def split_episodes(n, frac, seed):
    """Deterministic episode-level split: (train indices, validation indices)."""
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    k = int(round(n * frac)) if n > 1 else 0
    return sorted(idx[k:]), sorted(idx[:k])


class MLP:
    def __init__(self, sizes, seed):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0.0, 1.0 / math.sqrt(a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, x):
        hs = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.tanh(x)
            hs.append(x)
        return hs

    def predict(self, x):
        return self.forward(x)[-1]

    def loss_grads(self, x, y):
        hs = self.forward(x)
        out = hs[-1]
        L = len(self.W)
        loss = float(np.mean((out - y) ** 2))
        g = 2.0 * (out - y) / (out.shape[0] * out.shape[1])
        gW, gb = [None] * L, [None] * L
        for i in reversed(range(L)):
            gW[i] = hs[i].T @ g
            gb[i] = g.sum(axis=0)
            if i > 0:
                g = (g @ self.W[i].T) * (1.0 - hs[i] ** 2)
        return loss, gW, gb

    def save(self, path, **extra):
        arrays = {"W%d" % i: W for i, W in enumerate(self.W)}
        arrays.update({"b%d" % i: b for i, b in enumerate(self.b)})
        arrays.update(extra)
        np.savez_compressed(path, **arrays)


def train(model, X, Y, epochs, lr, batch, seed, Xv=None, Yv=None):
    """Adam with a cosine learning-rate schedule; returns per-epoch (train loss, validation loss)."""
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
            loss, gW, gb = model.loss_grads(X[idx], Y[idx])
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


class Norm:
    def __init__(self, A):
        self.mu = A.mean(axis=0)
        self.sd = np.maximum(A.std(axis=0), 1e-6)

    def f(self, A):
        return (A - self.mu) / self.sd

    def inv(self, A):
        return A * self.sd + self.mu


# ---------------------------------------------------------------- simulation (needs MuJoCo + run_so101)

class Sim:
    def __init__(self, S, model_dir):
        self.S = S
        self.mj = S.mujoco
        wrapper, self.hashes = S.get_model(model_dir)
        self.m = self.mj.MjModel.from_xml_path(wrapper)
        self.d = self.mj.MjData(self.m)
        self.arm = arm = S.Arm(self.m)
        S.reset(arm, self.m, self.d)
        base = self.d.xpos[arm.base_body].copy() if arm.base_body >= 0 else np.zeros(3)
        self.base_xy = base[:2]
        self.fwd, self.fwd_info = S.find_forward(arm, self.m, self.d, self.base_xy)
        self.fwd_angle = math.atan2(self.fwd[1], self.fwd[0])
        self.axis = S.approach_axis(arm, self.m, self.d)
        self.ends = S.gripper_ends(arm, self.m, self.d)
        if self.ends is None or arm.cube_q is None:
            raise RuntimeError("model has no gripper joint or no cube")
        acts = [arm.act.get(j) for j in arm.jids] + [arm.act.get(arm.gid)]
        if any(a is None for a in acts):
            raise RuntimeError("not every arm joint and the gripper has a joint actuator")
        self.acts = np.array(acts, dtype=int)
        self.lo = np.array([self.m.actuator_ctrlrange[a][0] if self.m.actuator_ctrllimited[a] else -np.inf
                            for a in acts])
        self.hi = np.array([self.m.actuator_ctrlrange[a][1] if self.m.actuator_ctrllimited[a] else np.inf
                            for a in acts])
        self.gq = self.m.jnt_qposadr[arm.gid]
        self.k = max(1, int(round(TICK_S / self.m.opt.timestep)))
        self.ticks = sum(int(round(p[2] / TICK_S)) for p in PHASES)

    def start(self, r, az):
        S = self.S
        c = S.target_point(self.base_xy, self.fwd, S.CUBE_HALF, r, az)
        yaw = self.fwd_angle + math.radians(az)
        S.reset(self.arm, self.m, self.d, (c[0], c[1], c[2], yaw))
        return c

    def obs(self, tick):
        d = self.d
        cube = d.xpos[self.arm.cube_body]
        return np.concatenate([d.qpos[self.arm.qadr], [d.qpos[self.gq]],
                               [cube[0] - self.base_xy[0], cube[1] - self.base_xy[1], cube[2]],
                               [tick / self.ticks]])

    def action(self):
        return self.d.ctrl[self.acts].copy()

    def apply(self, a):
        self.d.ctrl[self.acts] = np.clip(a, self.lo, self.hi)

    def finite(self):
        return bool(np.all(np.isfinite(self.d.qpos)))

    def cube_z(self):
        return float(self.d.xpos[self.arm.cube_body][2])


def scripted(sim, r, az, ikseed, record=True):
    """The scripted pick of run_so101.pick_trials, stepped in 20 Hz ticks; records (obs, command) pairs."""
    S, mj, m, d, arm = sim.S, sim.mj, sim.m, sim.d, sim.arm
    c = sim.start(r, az)
    ikrng = random.Random(ikseed)
    obs_l, act_l, phases = [], [], []
    tick, ok, z0, q_cmd = 0, True, None, None
    for name, dz, secs in PHASES:
        n = int(round(secs / TICK_S))
        steps = n * sim.k
        ramp = max(1, int(0.6 * steps))
        grip = sim.ends["open_cmd"] if name in ("open", "hover", "descend") else sim.ends["close_cmd"]
        q_from = q_to = None
        if dz is not None:
            if q_cmd is None:
                q_cmd = d.qpos[arm.qadr].copy()
            scratch = mj.MjData(m)
            scratch.qpos[:] = d.qpos
            q_sol, err, ang, _, _ = S.ik_restarts(arm, m, scratch, c + np.array([0.0, 0.0, dz]), ikrng, seeds=4,
                                                  axis_local=sim.axis, w_ori=0.3)
            q_from, q_to = q_cmd, q_sol
            phases.append({"phase": name, "ik_err_m": float(err), "axis_err_deg": None if ang is None else float(ang)})
        s = 0
        for _ in range(n):
            if record:
                obs_l.append(sim.obs(tick))
            for _ in range(sim.k):
                if q_to is not None:
                    alpha = min(1.0, (s + 1) / ramp)
                    S.set_ctrl(arm, m, d, q_from + alpha * (q_to - q_from), grip)
                else:
                    S.set_ctrl(arm, m, d, None, grip)
                mj.mj_step(m, d)
                s += 1
            if not sim.finite():
                ok = False
                break
            if record:
                act_l.append(sim.action())
            tick += 1
        if q_to is not None:
            q_cmd = q_to
        if name == "open":
            z0 = sim.cube_z()
        if not ok:
            break
    z1 = sim.cube_z() if ok else float("nan")
    lift = (z1 - z0) if (ok and z0 is not None) else float("nan")
    res = {"r": r, "az": az, "finite": ok, "lift_m": lift, "success": bool(ok and lift >= LIFT_OK), "phases": phases}
    if record:
        res["obs"] = np.array(obs_l)
        res["act"] = np.array(act_l)
    return res


def rollout(sim, r, az, act_fn):
    """Closed-loop episode: every 20 Hz tick, act_fn(obs, tick) gives the six servo targets."""
    sim.start(r, az)
    ok, z0 = True, None
    for tick in range(sim.ticks):
        sim.apply(act_fn(sim.obs(tick), tick))
        for _ in range(sim.k):
            sim.mj.mj_step(sim.m, sim.d)
        if not sim.finite():
            ok = False
            break
        if tick + 1 == OPEN_TICKS:
            z0 = sim.cube_z()
    z1 = sim.cube_z() if ok else float("nan")
    lift = (z1 - z0) if (ok and z0 is not None) else float("nan")
    return {"r": r, "az": az, "finite": ok, "lift_m": lift, "success": bool(ok and lift >= LIFT_OK)}


def pose_xy(r, az):
    a = math.radians(az)
    return (r * math.cos(a), r * math.sin(a))


def nearest(demos, r, az):
    x, y = pose_xy(r, az)
    return min(demos, key=lambda dm: (pose_xy(dm["r"], dm["az"])[0] - x) ** 2 + (pose_xy(dm["r"], dm["az"])[1] - y) ** 2)


def clean(rec):
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in rec.items() if k not in ("obs", "act")}


def own_hashes():
    here = os.path.dirname(os.path.abspath(__file__))
    out = {}
    for f in ("PLAN-so101-bc.md", "so101_bc.py", "bcgrade.py", "test_bcgrade.py", "test_so101_bc.py",
              "run_so101.py", "so101grade.py"):
        p = os.path.join(here, f)
        if os.path.exists(p):
            with open(p, "rb") as fh:
                out[f] = hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/out")
    ap.add_argument("--model-dir", default="menagerie_so101")
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()
    report = {"so101_bc": __version__, "bcgrade": BG.__version__, "python": sys.version.split()[0],
              "platform": platform.platform(), "numpy": np.__version__, "plan": "PLAN-so101-bc.md",
              "own_sha256": own_hashes(),
              "constants": {"TICK_S": TICK_S, "PHASES": PHASES, "R_IN": R_IN, "AZ_IN": AZ_IN, "R_OOD": R_OOD,
                            "DEMO_SEED": DEMO_SEED, "EVAL_SEED": EVAL_SEED, "OOD_SEED": OOD_SEED,
                            "N_DEMOS": N_DEMOS, "N_EVAL": N_EVAL, "N_OOD": N_OOD, "HIDDEN": HIDDEN,
                            "EPOCHS": EPOCHS, "LR": LR, "BATCH": BATCH, "TRAIN_SEED": TRAIN_SEED,
                            "VAL_FRAC": VAL_FRAC, "LIFT_OK": LIFT_OK},
              "by": "MV2 of Munim, Inc. Made with AI agents. Apache-2.0."}
    status = 0
    try:
        import run_so101 as S
        report["mujoco"] = S.mujoco.__version__
        report["run_so101"] = S.__version__
        report["menagerie_commit"] = S.MENAGERIE_SHA
        sim = Sim(S, a.model_dir)
        report["model_sha256"] = sim.hashes
        report["sim"] = {"timestep": sim.m.opt.timestep, "steps_per_tick": sim.k, "ticks": sim.ticks,
                         "forward": sim.fwd_info, "gripper": sim.ends}

        # 1. demonstrations
        demos, demo_rows = [], []
        for i, (r, az) in enumerate(sample_poses(DEMO_SEED, N_DEMOS, R_IN, AZ_IN)):
            rec = scripted(sim, r, az, ikseed=1000 + i)
            rec["demo"] = i
            demo_rows.append(clean(rec))
            if rec["success"] and len(rec["obs"]) == sim.ticks:
                demos.append(rec)
        report["demos"] = {"attempted": N_DEMOS, "kept": len(demos), "seconds": round(time.time() - t0, 1)}
        print(json.dumps({"demos": report["demos"]}), flush=True)
        if len(demos) < 20:
            raise RuntimeError("only %d successful demonstrations" % len(demos))

        # 2. behaviour cloning
        tr, va = split_episodes(len(demos), VAL_FRAC, TRAIN_SEED)
        X = np.concatenate([demos[i]["obs"] for i in tr])
        Y = np.concatenate([demos[i]["act"] for i in tr])
        nx, ny = Norm(X), Norm(Y)
        Xv = np.concatenate([demos[i]["obs"] for i in va]) if va else np.zeros((0, X.shape[1]))
        Yv = np.concatenate([demos[i]["act"] for i in va]) if va else np.zeros((0, Y.shape[1]))
        model = MLP((X.shape[1],) + HIDDEN + (Y.shape[1],), TRAIN_SEED)
        t1 = time.time()
        hist = train(model, nx.f(X), ny.f(Y), EPOCHS, LR, BATCH, TRAIN_SEED,
                     nx.f(Xv) if len(Xv) else None, ny.f(Yv) if len(Yv) else None)
        report["train"] = {"episodes_train": len(tr), "episodes_val": len(va), "samples_train": int(X.shape[0]),
                           "loss_first": hist[0], "loss_last": hist[-1],
                           "curve_every_10": [hist[i] for i in range(0, len(hist), 10)],
                           "seconds": round(time.time() - t1, 1)}
        model.save(os.path.join(a.out_dir, "policy.npz"), x_mu=nx.mu, x_sd=nx.sd, y_mu=ny.mu, y_sd=ny.sd)
        np.savez_compressed(os.path.join(a.out_dir, "demos.npz"),
                            obs=np.stack([dm["obs"] for dm in demos]), act=np.stack([dm["act"] for dm in demos]),
                            pose=np.array([[dm["r"], dm["az"]] for dm in demos]))
        print(json.dumps({"train": {k: report["train"][k] for k in ("loss_first", "loss_last", "seconds")}}), flush=True)

        def policy(o, tick):
            return ny.inv(model.predict(nx.f(o[None, :])))[0]

        # 3. evaluation
        rows = []
        for split, seed, n, r_rng in (("in", EVAL_SEED, N_EVAL, R_IN), ("ood", OOD_SEED, N_OOD, R_OOD)):
            for j, (r, az) in enumerate(sample_poses(seed, n, r_rng, AZ_IN)):
                row = {"split": split, "pose": j, "r": r, "az": az}
                row["scripted"] = clean(scripted(sim, r, az, ikseed=50000 + j + (0 if split == "in" else 1000),
                                                 record=False))
                row["policy"] = clean(rollout(sim, r, az, policy))
                if split == "in":
                    dm = nearest(demos, r, az)
                    row["replay_demo"] = dm["demo"]
                    row["replay"] = clean(rollout(sim, r, az, lambda o, tick, acts=dm["act"]: acts[tick]))
                rows.append(row)
        ins = [x for x in rows if x["split"] == "in"]
        ood = [x for x in rows if x["split"] == "ood"]
        counts = {"n_in": len(ins), "scripted_in": sum(x["scripted"]["success"] for x in ins),
                  "policy_in": sum(x["policy"]["success"] for x in ins),
                  "replay_in": sum(x["replay"]["success"] for x in ins),
                  "n_ood": len(ood), "scripted_ood": sum(x["scripted"]["success"] for x in ood),
                  "policy_ood": sum(x["policy"]["success"] for x in ood)}
        report["counts"] = counts
        report["grade"] = BG.grade(counts)
        with open(os.path.join(a.out_dir, "bc_rows.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for x in demo_rows:
                f.write(json.dumps(dict(x, kind="demo"), sort_keys=True) + "\n")
            for x in rows:
                f.write(json.dumps(dict(x, kind="eval"), sort_keys=True) + "\n")
    except Exception as exc:
        report["error"] = "%s: %s" % (type(exc).__name__, exc)
        report["traceback"] = traceback.format_exc()[-4000:]
        status = 1
    report["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(a.out_dir, "bc_report.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1, sort_keys=True, default=str)
    short = {k: report.get(k) for k in ("mujoco", "demos", "counts", "grade", "error", "seconds")}
    print(json.dumps(short, indent=1, sort_keys=True, default=str)[:6000], flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
