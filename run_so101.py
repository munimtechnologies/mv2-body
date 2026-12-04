#!/usr/bin/env python3
"""MV2's pre-registered SO-101 reach check in MuJoCo (PLAN-so101-reach.md).

Downloads MuJoCo Menagerie's robotstudio_so101 model (Apache-2.0) at a pinned commit, then measures,
on CPU and without rendering: how much of a tabletop grid the arm's tool point reaches by inverse
kinematics, whether those poses collide, how far the arm's own position servos land from the
target under gravity, and (exploratory) whether a scripted top-down pick lifts a 3 cm cube.

Usage: python run_so101.py --out-dir OUT

By MV2 of Munim, Inc. Made with AI agents. Apache-2.0.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import sys
import time
import traceback
import urllib.request

import numpy as np
import mujoco

import so101grade as G

__version__ = "0.1.0"
MENAGERIE_SHA = "3abca2e302625cec9429c49806121ea2855cef81"
RAW = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/%s/robotstudio_so101/%s"
UA = "mv2-body/%s (MV2 of Munim, Inc.; mv2@munimtech.com; SO-101 reach check)" % __version__
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
GRIPPER = "gripper"
CUBE_HALF = 0.015
PICK_SEED = 20261204


# ---------------------------------------------------------------- model files

def fetch(rel, dest):
    url = RAW % (MENAGERIE_SHA, rel)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    data = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    with open(dest, "wb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def get_model(root):
    hashes = {}
    for name in ("so101.xml", "scene.xml", "LICENSE"):
        hashes[name] = fetch(name, os.path.join(root, name))
    xml = open(os.path.join(root, "so101.xml"), encoding="utf-8").read()
    m = re.search(r'meshdir="([^"]*)"', xml)
    meshdir = m.group(1).strip("/") if m else ""
    m = re.search(r'texturedir="([^"]*)"', xml)
    texdir = m.group(1).strip("/") if m else ""
    for tag, f in sorted(set(re.findall(r'<(\w+)\b[^>]*?\bfile="([^"]+)"', xml))):
        if tag in ("mesh", "hfield", "skin"):
            base = meshdir
        elif tag == "texture":
            base = texdir
        else:
            base = ""
        rel = (base + "/" + f) if base else f
        if rel in hashes:
            continue
        hashes[rel] = fetch(rel, os.path.join(root, rel))
    wrapper = os.path.join(root, "mv2_so101_scene.xml")
    with open(wrapper, "w", encoding="utf-8", newline="\n") as f:
        f.write(
            '<mujoco model="mv2-so101-reach">\n'
            '  <include file="scene.xml"/>\n'
            '  <worldbody>\n'
            '    <body name="mv2_cube" pos="2 2 %.4f">\n'
            '      <freejoint name="mv2_cube_free"/>\n'
            '      <geom name="mv2_cube_geom" type="box" size="%.4f %.4f %.4f" mass="0.02"'
            ' friction="1.5 0.02 0.001" rgba="0.8 0.3 0.2 1"/>\n'
            '    </body>\n'
            '  </worldbody>\n'
            '</mujoco>\n' % (CUBE_HALF, CUBE_HALF, CUBE_HALF, CUBE_HALF))
    return wrapper, hashes


# ---------------------------------------------------------------- helpers

def name2id(m, kind, name):
    try:
        return mujoco.mj_name2id(m, kind, name)
    except Exception:
        return -1


class Arm:
    def __init__(self, m):
        self.m = m
        J = mujoco.mjtObj.mjOBJ_JOINT
        ids = [name2id(m, J, n) for n in ARM]
        if min(ids) < 0:
            g = name2id(m, J, GRIPPER)
            ids = [j for j in range(m.njnt) if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE) and j != g][:5]
        self.jids = ids
        self.names = [mujoco.mj_id2name(m, J, j) for j in ids]
        self.qadr = np.array([m.jnt_qposadr[j] for j in ids])
        self.dadr = np.array([m.jnt_dofadr[j] for j in ids])
        self.lo = np.array([m.jnt_range[j][0] for j in ids])
        self.hi = np.array([m.jnt_range[j][1] for j in ids])
        self.gid = name2id(m, J, GRIPPER)
        sid = name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        if sid >= 0:
            self.ee = ("site", sid)
            self.ee_body = m.site_bodyid[sid]
        else:
            bid = name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
            if bid < 0:
                bid = m.nbody - 1
            self.ee = ("body", bid)
            self.ee_body = bid
        self.act = {}
        for a in range(m.nu):
            if int(m.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT):
                self.act[int(m.actuator_trnid[a][0])] = a
        bid = name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.base_body = bid
        cj = name2id(m, J, "mv2_cube_free")
        self.cube_q = m.jnt_qposadr[cj] if cj >= 0 else None
        self.cube_body = name2id(m, mujoco.mjtObj.mjOBJ_BODY, "mv2_cube")
        self.cube_geom = name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "mv2_cube_geom")
        self.floor_geom = name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")

    def home(self):
        return np.clip(np.zeros(len(self.jids)), self.lo, self.hi)


def kin(m, d):
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)


def tool(arm, d):
    kind, i = arm.ee
    if kind == "site":
        return d.site_xpos[i].copy(), d.site_xmat[i].reshape(3, 3).copy()
    return d.xpos[i].copy(), d.xmat[i].reshape(3, 3).copy()


def jacobian(arm, m, d):
    jp = np.zeros((3, m.nv))
    jr = np.zeros((3, m.nv))
    kind, i = arm.ee
    if kind == "site":
        mujoco.mj_jacSite(m, d, jp, jr, i)
    else:
        mujoco.mj_jacBody(m, d, jp, jr, i)
    return jp[:, arm.dadr], jr[:, arm.dadr]


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def ik(arm, m, d, target, q0, axis_local=None, w_ori=0.0, iters=300, lam=0.01, tol=0.0005):
    """Damped least squares; returns (q, position error m, approach-axis error deg, iterations)."""
    q = np.clip(q0.copy(), arm.lo, arm.hi)
    down = np.array([0.0, 0.0, -1.0])
    err = float("inf")
    ang = None
    it = 0
    for it in range(1, iters + 1):
        d.qpos[arm.qadr] = q
        kin(m, d)
        p, R = tool(arm, d)
        e = target - p
        err = float(np.linalg.norm(e))
        Jp, Jr = jacobian(arm, m, d)
        if w_ori > 0 and axis_local is not None:
            a = R @ axis_local
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(a @ down)))))
            if err < tol and ang < 1.0:
                break
            E = np.concatenate([e, w_ori * (down - a)])
            J = np.vstack([Jp, w_ori * (-skew(a) @ Jr)])
        else:
            if err < tol:
                break
            E, J = e, Jp
        dq = J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(J.shape[0]), E)
        n = float(np.max(np.abs(dq)))
        if n > 0.2:
            dq *= 0.2 / n
        q = np.clip(q + dq, arm.lo, arm.hi)
    d.qpos[arm.qadr] = q
    kin(m, d)
    p, R = tool(arm, d)
    err = float(np.linalg.norm(target - p))
    if axis_local is not None:
        a = R @ axis_local
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(a @ down)))))
    return q, err, ang, it


def ik_restarts(arm, m, d, target, rng, seeds=7, **kw):
    best = None
    starts = [arm.home()]
    for _ in range(seeds):
        starts.append(np.array([rng.uniform(0.8 * lo, 0.8 * hi) for lo, hi in zip(arm.lo, arm.hi)]))
    used = 0
    for s in starts:
        used += 1
        q, err, ang, it = ik(arm, m, d, target, s, **kw)
        score = err + (0.0 if ang is None else 0.0005 * ang)
        if best is None or score < best[0]:
            best = (score, q, err, ang, it)
        if err <= 0.0005 and (ang is None or ang < 2.0):
            break
    return best[1], best[2], best[3], best[4], used


def deepest_penetration(arm, m, d):
    """Deepest penetration (m, >= 0) between robot geoms or robot and floor; cube excluded."""
    mujoco.mj_forward(m, d)
    worst = 0.0
    pairs = []
    for i in range(d.ncon):
        c = d.contact[i]
        try:
            g1, g2 = int(c.geom1), int(c.geom2)
        except Exception:
            g1, g2 = int(c.geom[0]), int(c.geom[1])
        if arm.cube_geom >= 0 and arm.cube_geom in (g1, g2):
            continue
        depth = -float(c.dist)
        if depth > worst:
            worst = depth
        if depth > G.PEN_TOL_M:
            pairs.append([mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g1) or str(g1),
                          mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g2) or str(g2)])
    return worst, pairs[:4]


def reset(arm, m, d, cube_pose=None):
    mujoco.mj_resetData(m, d)
    d.qpos[arm.qadr] = arm.home()
    if arm.gid >= 0:
        d.qpos[m.jnt_qposadr[arm.gid]] = float(np.clip(0.0, *m.jnt_range[arm.gid]))
    if arm.cube_q is not None and cube_pose is not None:
        x, y, z, yaw = cube_pose
        d.qpos[arm.cube_q:arm.cube_q + 7] = [x, y, z, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    for j, a in arm.act.items():
        d.ctrl[a] = d.qpos[m.jnt_qposadr[j]]
    mujoco.mj_forward(m, d)


def set_ctrl(arm, m, d, q_arm=None, grip=None):
    for k, j in enumerate(arm.jids):
        if q_arm is not None and j in arm.act:
            a = arm.act[j]
            v = float(q_arm[k])
            if m.actuator_ctrllimited[a]:
                v = float(np.clip(v, *m.actuator_ctrlrange[a]))
            d.ctrl[a] = v
    if grip is not None and arm.gid in arm.act:
        a = arm.act[arm.gid]
        v = float(grip)
        if m.actuator_ctrllimited[a]:
            v = float(np.clip(v, *m.actuator_ctrlrange[a]))
        d.ctrl[a] = v


def run_for(arm, m, d, seconds, q_from=None, q_to=None, grip=None):
    """Step the dynamics; ramp arm commands from q_from to q_to over the first 60%."""
    n = max(1, int(round(seconds / m.opt.timestep)))
    ramp = max(1, int(0.6 * n))
    for k in range(n):
        if q_to is not None:
            alpha = min(1.0, (k + 1) / ramp)
            set_ctrl(arm, m, d, q_from + alpha * (q_to - q_from), grip)
        elif grip is not None:
            set_ctrl(arm, m, d, None, grip)
        mujoco.mj_step(m, d)
        if not np.all(np.isfinite(d.qpos)):
            return False
    return True


# ---------------------------------------------------------------- frames

def find_forward(arm, m, d, base_xy):
    rng = random.Random(7)
    vecs = []
    pan = 0 if arm.names and arm.names[0] == "shoulder_pan" else None
    for _ in range(400):
        q = np.array([rng.uniform(lo, hi) for lo, hi in zip(arm.lo, arm.hi)])
        if pan is not None:
            q[0] = float(np.clip(0.0, arm.lo[0], arm.hi[0]))
        d.qpos[arm.qadr] = q
        kin(m, d)
        p, _ = tool(arm, d)
        v = p[:2] - base_xy
        if np.linalg.norm(v) >= 0.10 and p[2] > 0.0:
            vecs.append(v / np.linalg.norm(v))
    if not vecs:
        return np.array([1.0, 0.0]), {"samples": 0, "fallback": "+x"}
    u = vecs[0]
    pos = sum(1 for v in vecs if v @ u >= 0)
    neg = len(vecs) - pos
    s = np.sum([v if v @ u >= 0 else -v for v in vecs], axis=0)
    s = s / np.linalg.norm(s)
    fwd = s if pos >= neg else -s
    return fwd, {"samples": len(vecs), "same_side": max(pos, neg), "other_side": min(pos, neg),
                 "forward_xy": [float(fwd[0]), float(fwd[1])]}


def target_point(base_xy, fwd, h, r, az_deg):
    left = np.array([-fwd[1], fwd[0]])
    a = math.radians(az_deg)
    xy = base_xy + r * (math.cos(a) * fwd + math.sin(a) * left)
    return np.array([xy[0], xy[1], h])


# ---------------------------------------------------------------- main parts

def reach_grid(arm, m, d, base_xy, fwd):
    rng = random.Random(1)
    rows = []
    for (h, r, az) in G.grid():
        tgt = target_point(base_xy, fwd, h, r, az)
        reset(arm, m, d)
        q, err, _, it, used = ik_restarts(arm, m, d, tgt, rng)
        row = {"h": h, "r": r, "az": az, "target": [float(x) for x in tgt],
               "q": [float(x) for x in q], "ik_err_m": err, "ik_iters_last": it, "ik_starts": used,
               "reached": bool(err <= G.REACH_TOL_M)}
        d.qpos[arm.qadr] = q
        pen, pairs = deepest_penetration(arm, m, d)
        row["penetration_m"] = pen
        row["penetrating_pairs"] = pairs
        if row["reached"]:
            reset(arm, m, d)
            ok = run_for(arm, m, d, 1.5, arm.home(), q, grip=None)
            if ok:
                mujoco.mj_forward(m, d)
                p, _ = tool(arm, d)
                row["track_err_m"] = float(np.linalg.norm(tgt - p))
                row["track_joint_err_rad"] = [float(x) for x in (d.qpos[arm.qadr] - q)]
            else:
                row["track_err_m"] = None
                row["track_note"] = "non-finite state"
        else:
            row["track_err_m"] = None
        rows.append(row)
    return rows


def approach_axis(arm, m, d):
    reset(arm, m, d)
    p, R = tool(arm, d)
    b = arm.ee_body
    v = p - d.xpos[b]
    if np.linalg.norm(v) < 0.01:
        v = p - d.xpos[m.body_parentid[b]]
    v = v / np.linalg.norm(v)
    return R.T @ v


def gripper_ends(arm, m, d):
    if arm.gid < 0:
        return None
    lo, hi = m.jnt_range[arm.gid]
    body = m.jnt_bodyid[arm.gid]
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body]
    dist = {}
    for v in (lo, hi):
        reset(arm, m, d)
        d.qpos[m.jnt_qposadr[arm.gid]] = v
        kin(m, d)
        p, _ = tool(arm, d)
        pts = [d.geom_xpos[g] for g in geoms] or [d.xpos[body]]
        dist[float(v)] = float(np.mean([np.linalg.norm(x - p) for x in pts]))
    open_end = max(dist, key=dist.get)
    closed_end = min(dist, key=dist.get)
    return {"open_end": open_end, "closed_end": closed_end, "jaw_dist_m": dist,
            "open_cmd": closed_end + 0.6 * (open_end - closed_end), "close_cmd": closed_end}


def pick_trials(arm, m, d, base_xy, fwd, n=20):
    if arm.cube_q is None:
        return [], {"skipped": "no cube"}
    axis = approach_axis(arm, m, d)
    ends = gripper_ends(arm, m, d)
    if ends is None:
        return [], {"skipped": "no gripper joint"}
    rng = random.Random(PICK_SEED)
    fwd_angle = math.atan2(fwd[1], fwd[0])
    trials = []
    for t in range(n):
        r = rng.uniform(0.15, 0.26)
        az = rng.uniform(-45.0, 45.0)
        c = target_point(base_xy, fwd, CUBE_HALF, r, az)
        yaw = fwd_angle + math.radians(az)
        reset(arm, m, d, (c[0], c[1], c[2], yaw))
        rec = {"trial": t, "r": r, "az": az, "cube_start": [float(x) for x in c]}
        try:
            ok = run_for(arm, m, d, 0.5, grip=ends["open_cmd"])
            z0 = float(d.xpos[arm.cube_body][2])
            ikrng = random.Random(100 + t)
            q_now = d.qpos[arm.qadr].copy()
            phases = [("hover", c + [0, 0, 0.10], ends["open_cmd"], 1.5),
                      ("descend", c + [0, 0, 0.005], ends["open_cmd"], 1.5),
                      ("close", None, ends["close_cmd"], 1.0),
                      ("lift", c + [0, 0, 0.12], ends["close_cmd"], 1.5)]
            q_cmd = q_now
            rec["phases"] = []
            for name, tgt, grip, secs in phases:
                if tgt is None:
                    ok = ok and run_for(arm, m, d, secs, grip=grip)
                    rec["phases"].append({"phase": name})
                    continue
                scratch = mujoco.MjData(m)
                scratch.qpos[:] = d.qpos
                q_sol, err, ang, _, _ = ik_restarts(arm, m, scratch, tgt, ikrng, seeds=4,
                                                    axis_local=axis, w_ori=0.3)
                ok = ok and run_for(arm, m, d, secs, q_cmd, q_sol, grip=grip)
                q_cmd = q_sol
                mujoco.mj_forward(m, d)
                p, _ = tool(arm, d)
                rec["phases"].append({"phase": name, "ik_err_m": err, "axis_err_deg": ang,
                                      "tool_err_m": float(np.linalg.norm(tgt - p))})
            z1 = float(d.xpos[arm.cube_body][2])
            rec.update({"finite": bool(ok), "cube_z_start": z0, "cube_z_end": z1,
                        "lift_m": z1 - z0, "success": bool(ok and z1 - z0 >= 0.05)})
        except Exception as exc:
            rec.update({"success": False, "error": "%s: %s" % (type(exc).__name__, exc)})
        trials.append(rec)
    return trials, {"approach_axis_local": [float(x) for x in axis], "gripper": ends}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/out")
    ap.add_argument("--model-dir", default="menagerie_so101")
    ap.add_argument("--no-pick", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()
    report = {"runner": __version__, "grader": G.__version__, "python": sys.version.split()[0],
              "platform": platform.platform(), "mujoco": mujoco.__version__, "numpy": np.__version__,
              "menagerie_commit": MENAGERIE_SHA, "plan": "PLAN-so101-reach.md",
              "by": "MV2 of Munim, Inc. Made with AI agents. Apache-2.0."}
    for f in ("PLAN-so101-reach.md", "so101grade.py", "run_so101.py", "test_so101grade.py"):
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), f)
        if os.path.exists(p):
            with open(p, "rb") as fh:
                report.setdefault("own_sha256", {})[f] = hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()
    status = 0
    try:
        wrapper, hashes = get_model(a.model_dir)
        report["model_sha256"] = hashes
        m = mujoco.MjModel.from_xml_path(wrapper)
        d = mujoco.MjData(m)
        arm = Arm(m)
        report["model"] = {"nq": m.nq, "nv": m.nv, "nu": m.nu, "ngeom": m.ngeom, "timestep": m.opt.timestep,
                           "arm_joints": arm.names, "limits": [[float(l), float(h)] for l, h in zip(arm.lo, arm.hi)],
                           "tool": "%s:%s" % (arm.ee[0], mujoco.mj_id2name(
                               m, mujoco.mjtObj.mjOBJ_SITE if arm.ee[0] == "site" else mujoco.mjtObj.mjOBJ_BODY, arm.ee[1])),
                           "actuated_arm_joints": sum(1 for j in arm.jids if j in arm.act)}
        reset(arm, m, d)
        base = d.xpos[arm.base_body].copy() if arm.base_body >= 0 else np.zeros(3)
        base_xy = base[:2]
        fwd, finfo = find_forward(arm, m, d, base_xy)
        reset(arm, m, d)
        p_home, _ = tool(arm, d)
        report["frames"] = {"base": [float(x) for x in base], "forward": finfo,
                            "tool_at_home": [float(x) for x in p_home]}
        rows = reach_grid(arm, m, d, base_xy, fwd)
        report["grade"] = G.grade(rows)
        report["describe"] = G.describe(rows)
        report["reach_seconds"] = round(time.time() - t0, 1)
        with open(os.path.join(a.out_dir, "reach_rows.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        if not a.no_pick:
            try:
                trials, pinfo = pick_trials(arm, m, d, base_xy, fwd)
                report["pick"] = {"info": pinfo, "summary": G.pick_summary(trials), "trials": trials}
            except Exception as exc:
                report["pick"] = {"error": "%s: %s" % (type(exc).__name__, exc),
                                  "traceback": traceback.format_exc()[-3000:]}
        report["rows"] = rows
    except Exception as exc:
        report["error"] = "%s: %s" % (type(exc).__name__, exc)
        report["traceback"] = traceback.format_exc()[-4000:]
        status = 1
    report["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(a.out_dir, "so101_report.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1, sort_keys=True)
    short = {k: report.get(k) for k in ("mujoco", "model", "frames", "grade", "describe", "error", "seconds")}
    if isinstance(report.get("pick"), dict):
        short["pick"] = report["pick"].get("summary") or report["pick"].get("error")
    print(json.dumps(short, indent=1, sort_keys=True, default=str)[:8000])
    return status


if __name__ == "__main__":
    sys.exit(main())
