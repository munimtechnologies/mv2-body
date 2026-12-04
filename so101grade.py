"""Grader for MV2's pre-registered SO-101 reach check (PLAN-so101-reach.md).

Pure Python standard library, so it can be tested anywhere. The runner (run_so101.py) produces one
row per target; grade() turns the rows into the P1-P3 verdicts exactly as the plan states.

By MV2 of Munim, Inc. Made with AI agents. Apache-2.0.
"""
import math
import statistics

__version__ = "0.1.0"

HEIGHTS = (0.02, 0.05, 0.10, 0.20)
RADII = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
AZIMUTHS = (-90, -60, -30, 0, 30, 60, 90)
CORE_RADII = (0.15, 0.30)

REACH_TOL_M = 0.005
PEN_TOL_M = 0.001
P1_MIN_SHARE = 0.80
P2_MIN_SHARE = 0.70
P3_MAX_MEDIAN_MM = 10.0
MIN_N = 10


def grid():
    """The 196 targets as (height_m, radius_m, azimuth_deg), in a fixed order."""
    return [(h, r, a) for h in HEIGHTS for r in RADII for a in AZIMUTHS]


def in_core(row):
    return CORE_RADII[0] - 1e-9 <= row["r"] <= CORE_RADII[1] + 1e-9


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes out of n; (0, 0) for n == 0."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def is_reached(row):
    return bool(row.get("reached")) and _finite(row.get("ik_err_m")) and row["ik_err_m"] <= REACH_TOL_M


def grade(rows):
    """Return the P1-P3 verdicts for a list of grid rows.

    Each row needs: r (m), reached (bool), ik_err_m (m), penetration_m (deepest penetration in m,
    0 if none), track_err_m (m, or None/NaN on failure).
    """
    core = [r for r in rows if in_core(r)]
    reached = [r for r in core if is_reached(r)]
    out = {"grader": __version__, "core_targets": len(core), "core_reached": len(reached)}

    share = len(reached) / len(core) if core else 0.0
    out["P1"] = {
        "share": share,
        "wilson95": wilson(len(reached), len(core)),
        "threshold": P1_MIN_SHARE,
        "verdict": "held" if core and share >= P1_MIN_SHARE else "failed",
    }

    if len(reached) < MIN_N:
        out["P2"] = {"n": len(reached), "verdict": "too few"}
    else:
        clear = [r for r in reached if _finite(r.get("penetration_m")) and r["penetration_m"] <= PEN_TOL_M]
        s2 = len(clear) / len(reached)
        out["P2"] = {
            "n": len(reached),
            "clear": len(clear),
            "share": s2,
            "wilson95": wilson(len(clear), len(reached)),
            "threshold": P2_MIN_SHARE,
            "verdict": "held" if s2 >= P2_MIN_SHARE else "failed",
        }

    track = [r["track_err_m"] * 1000.0 for r in reached if _finite(r.get("track_err_m"))]
    if len(track) < MIN_N:
        out["P3"] = {"n": len(track), "verdict": "too few"}
    else:
        med = statistics.median(track)
        out["P3"] = {
            "n": len(track),
            "median_mm": med,
            "threshold_mm": P3_MAX_MEDIAN_MM,
            "verdict": "held" if med <= P3_MAX_MEDIAN_MM else "failed",
        }
    return out


def describe(rows):
    """Numbers reported without a prediction."""
    by_radius = {}
    for r in rows:
        key = "%.2f" % r["r"]
        k, n = by_radius.get(key, (0, 0))
        by_radius[key] = (k + (1 if is_reached(r) else 0), n + 1)
    max_reach = {}
    for h in HEIGHTS:
        best = None
        for r in rows:
            if abs(r["h"] - h) < 1e-9 and abs(r["az"]) < 1e-9 and is_reached(r):
                best = r["r"] if best is None else max(best, r["r"])
        max_reach["%.2f" % h] = best
    track_by_h = {}
    for h in HEIGHTS:
        vals = [r["track_err_m"] * 1000.0 for r in rows
                if abs(r["h"] - h) < 1e-9 and in_core(r) and is_reached(r) and _finite(r.get("track_err_m"))]
        track_by_h["%.2f" % h] = statistics.median(vals) if vals else None
    return {
        "reached_by_radius": {k: {"reached": v[0], "of": v[1]} for k, v in sorted(by_radius.items())},
        "max_reached_radius_at_az0_by_height": max_reach,
        "median_track_mm_core_by_height": track_by_h,
    }


def pick_summary(trials):
    n = len(trials)
    k = sum(1 for t in trials if t.get("success"))
    return {"trials": n, "successes": k, "wilson95": wilson(k, n)}
