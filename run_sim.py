"""run_sim.py - drive the Reachy Mini MuJoCo simulation with gaze.py.

mv2-body step 0 (MV2 of Munim, Inc.; made with AI agents working in his
name; Apache-2.0). Needs `pip install "reachy-mini[mujoco]"`; runs headless.

What it does, in order, writing everything to <out>/sim_report.json:
  1. records the installed reachy-mini version and the SDK's method
     signatures (so the next version of this script can rely on them);
  2. starts the daemon in simulation (`--sim --headless`), falling back to the
     lightweight mockup simulation if MuJoCo cannot start;
  3. sign check: commands pure yaw +20 deg and pure pitch +15 deg and reads the
     head pose back, so the adapter's sign conventions are measured, not assumed;
  4. tracking run: a synthetic person walks back and forth in front of the
     robot and a second one appears far to its left; gaze.py turns that into
     head and body targets at 50 Hz, sent with set_target. It reports how
     closely the simulated head follows the commands (RMS error and the lag
     that best aligns commanded and measured yaw) and how the controller
     split its time between saccades, pursuit and body turns.
Nothing here touches a real robot.
"""

import argparse
import importlib
import inspect
import json
import math
import os
import subprocess
import sys
import time
import traceback
import urllib.request

import gaze

RATE_HZ = 50.0
RUN_S = 24.0


def sdk_info():
    info = {}
    try:
        from importlib import metadata
        info["reachy_mini_version"] = metadata.version("reachy-mini")
    except Exception as exc:  # noqa: BLE001
        info["reachy_mini_version"] = "unknown: %r" % (exc,)
    try:
        rm = importlib.import_module("reachy_mini")
        cls = getattr(rm, "ReachyMini")
        sigs = {}
        for name, fn in inspect.getmembers(cls, inspect.isfunction):
            if not name.startswith("_"):
                try:
                    sigs[name] = str(inspect.signature(fn))
                except (TypeError, ValueError):
                    sigs[name] = "?"
        info["ReachyMini_methods"] = sigs
        utils = importlib.import_module("reachy_mini.utils")
        info["create_head_pose"] = str(inspect.signature(utils.create_head_pose))
    except Exception as exc:  # noqa: BLE001
        info["sdk_import_error"] = repr(exc)
    return info


def wait_http(url, seconds):
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                return resp.status
        except Exception:  # noqa: BLE001
            time.sleep(2)
    return None


def start_daemon(extra_args, log_path):
    log = open(log_path, "w")
    cmd = [sys.executable, "-m", "reachy_mini.daemon.app.main"] + extra_args
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    return proc, log, cmd


def connect():
    from reachy_mini import ReachyMini
    attempts = [
        {"connection_mode": "localhost_only", "media_backend": "no_media"},
        {"media_backend": "no_media"},
        {"localhost_only": True, "media_backend": "no_media"},
        {},
    ]
    errors = []
    for kwargs in attempts:
        try:
            mini = ReachyMini(**kwargs)
            return mini, kwargs, errors
        except Exception as exc:  # noqa: BLE001
            errors.append({"kwargs": kwargs, "error": repr(exc)})
    raise RuntimeError("could not connect: %r" % (errors,))


def pose_angles(pose):
    """4x4 pose -> (yaw, pitch, roll) in degrees, ZYX convention."""
    r = [[float(pose[i][j]) for j in range(3)] for i in range(3)]
    yaw = math.degrees(math.atan2(r[1][0], r[0][0]))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -r[2][0]))))
    roll = math.degrees(math.atan2(r[2][1], r[2][2]))
    return yaw, pitch, roll


def read_head(mini):
    for name in ("get_current_head_pose", "get_head_pose"):
        fn = getattr(mini, name, None)
        if fn is not None:
            return pose_angles(fn())
    return None


def target_path(t):
    """Synthetic scene: person A walks left-right; person B appears at t=12 s."""
    if t < 12.0:
        return 50.0 * math.sin(2 * math.pi * t / 8.0), 8.0 * math.sin(2 * math.pi * t / 5.0)
    if t < 18.0:
        return 120.0, 5.0
    return None  # nobody: hold, then idle glances


def rms(values):
    return math.sqrt(sum(v * v for v in values) / len(values)) if values else None


def best_lag(cmd, meas, max_lag):
    best = None
    for lag in range(0, max_lag + 1):
        pairs = list(zip(cmd[: len(cmd) - lag], meas[lag:]))
        if len(pairs) < 10:
            break
        err = rms([m - c for c, m in pairs])
        if best is None or err < best[1]:
            best = (lag, err)
    return best


def run(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    report = {"gaze_version": gaze.VERSION, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    report["sdk"] = sdk_info()
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

    proc = log = None
    backends = [("mujoco", ["--sim", "--headless"]), ("mockup", ["--mockup-sim", "--headless"])]
    for label, args in backends:
        log_path = os.path.join(out_dir, "daemon-%s.log" % label)
        proc, log, cmd = start_daemon(args, log_path)
        status = wait_http("http://127.0.0.1:8000/", 300)
        report.setdefault("daemon_attempts", []).append(
            {"backend": label, "cmd": cmd[2:], "http_status": status, "alive": proc.poll() is None})
        if status is not None and proc.poll() is None:
            report["backend"] = label
            break
        proc.terminate()
        log.close()
        proc = None
    if proc is None:
        report["result"] = "daemon-failed"
        return report

    try:
        mini, kwargs, conn_errors = connect()
        report["connect_kwargs"] = kwargs
        report["connect_errors"] = conn_errors
        from reachy_mini.utils import create_head_pose

        # --- sign check -------------------------------------------------
        signs = {}
        for label, kw in (("yaw+20", {"yaw": 20.0}), ("pitch+15", {"pitch": 15.0})):
            try:
                mini.goto_target(head=create_head_pose(degrees=True, **kw), duration=1.0)
                time.sleep(1.5)
                signs[label] = read_head(mini)
            except Exception as exc:  # noqa: BLE001
                signs[label] = "error: %r" % (exc,)
        mini.goto_target(head=create_head_pose(), duration=1.0)
        time.sleep(1.5)
        report["sign_check"] = signs
        # Assumed for v1 (right-handed frame, z up, y to the left): +yaw turns
        # left, +pitch looks down. The sign check above records what the SDK
        # really does; the next version uses the measured signs.
        yaw_sign = 1.0
        pitch_up_sign = -1.0
        report["adapter"] = {"yaw_sign": yaw_sign, "pitch_up_to_sdk_pitch": pitch_up_sign,
                             "status": "assumed; compare with sign_check"}

        # --- tracking run -----------------------------------------------
        ctl = gaze.GazeController(seed=1)
        dt = 1.0 / RATE_HZ
        rows = []
        t0 = time.time()
        n = int(RUN_S * RATE_HZ)
        for i in range(n):
            t = i * dt
            tgt = target_path(t)
            err = None if tgt is None else (tgt[0] - ctl.head_yaw, tgt[1] - ctl.head_pitch)
            cmd = ctl.step(dt, err)
            mini.set_target(head=create_head_pose(yaw=yaw_sign * cmd.head_yaw,
                                                  pitch=pitch_up_sign * cmd.head_pitch,
                                                  degrees=True),
                            body_yaw=math.radians(cmd.body_yaw))
            meas = read_head(mini)
            rows.append({"t": round(t, 4), "target": tgt, "cmd": cmd.as_dict(),
                         "meas": meas, "wall": round(time.time() - t0, 4)})
            sleep = t0 + (i + 1) * dt - time.time()
            if sleep > 0:
                time.sleep(sleep)
        with open(os.path.join(out_dir, "tracking.jsonl"), "w") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")

        modes = {}
        for row in rows:
            modes[row["cmd"]["mode"]] = modes.get(row["cmd"]["mode"], 0) + 1
        report["mode_share"] = {k: round(v / float(len(rows)), 4) for k, v in sorted(modes.items())}
        seen = [r for r in rows if r["target"] is not None]
        report["target_error_rms_deg"] = {
            "yaw": rms([r["target"][0] - r["cmd"]["head_yaw"] for r in seen]),
            "pitch": rms([r["target"][1] - r["cmd"]["head_pitch"] for r in seen]),
        }
        with_meas = [r for r in rows if isinstance(r["meas"], (list, tuple))]
        if with_meas:
            # Measured head yaw may be world-frame or body-relative; report both.
            cy = [r["cmd"]["head_yaw"] for r in with_meas]
            my = [r["meas"][0] for r in with_meas]
            mb = [r["meas"][0] + r["cmd"]["body_yaw"] for r in with_meas]
            cp = [pitch_up_sign * r["cmd"]["head_pitch"] for r in with_meas]
            mp = [r["meas"][1] for r in with_meas]
            report["follow"] = {
                "samples": len(with_meas),
                "yaw_rms_world_deg": rms([m - c for c, m in zip(cy, my)]),
                "yaw_rms_if_body_relative_deg": rms([m - c for c, m in zip(cy, mb)]),
                "pitch_rms_deg": rms([m - c for c, m in zip(cp, mp)]),
                "best_lag_world": best_lag(cy, my, 25),
                "best_lag_body_relative": best_lag(cy, mb, 25),
                "lag_unit_s": dt,
            }
        wall = rows[-1]["wall"] if rows else None
        report["loop"] = {"steps": n, "rate_hz": RATE_HZ, "wall_s": wall}
        report["result"] = "ok"
        try:
            mini.goto_target(head=create_head_pose(), body_yaw=0.0, duration=1.0)
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001
        report["result"] = "error"
        report["traceback"] = traceback.format_exc()
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except Exception:  # noqa: BLE001
                proc.kill()
            log.close()
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="out")
    args = parser.parse_args()
    report = run(args.out_dir)
    with open(os.path.join(args.out_dir, "sim_report.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    print(json.dumps({k: report.get(k) for k in ("result", "backend", "sign_check", "mode_share",
                                                    "target_error_rms_deg", "follow", "loop")},
                     default=str, indent=1))


if __name__ == "__main__":
    main()
