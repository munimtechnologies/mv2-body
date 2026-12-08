# Copyright 2026 MV2, Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
# Made with AI agents working in MV2's name.
"""bcgrade.py: the frozen grader of MV2's SO-101 learned-pick check (PLAN-so101-bc.md). Standard library only.

grade(counts) takes the success counts that so101_bc.py measures and applies the plan's rules:

  valid  the scripted reference lifts the cube in >= SCRIPTED_MIN of the N_IN held-out in-distribution poses
         (otherwise the demonstrations themselves are broken and Q1/Q2 are "invalid", not failed);
  Q1     the learned policy lifts the cube in >= Q1_MIN of the N_IN held-out poses;
  Q2     the learned policy succeeds at least as often as replaying the nearest demonstration open-loop
         on the same N_IN poses;
  Q3     (exploratory, not graded) the policy's success rate on the N_OOD poses just beyond the demonstrated
         reach band is lower than its in-distribution rate.
"""

import math

__version__ = "0.1.0"
N_IN = 50
SCRIPTED_MIN = 45
Q1_MIN = 35


def wilson(k, n, z=1.959964):
    """95% Wilson score interval for k successes out of n, as (low, high); (0, 1) when n == 0."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(max(0.0, mid - half), 4), round(min(1.0, mid + half), 4))


def rate(k, n):
    return {"k": k, "n": n, "rate": None if n == 0 else round(k / n, 4), "ci95": wilson(k, n)}


def grade(c):
    """c: {"n_in", "scripted_in", "policy_in", "replay_in", "n_ood", "policy_ood", "scripted_ood"}."""
    n_in = int(c["n_in"])
    out = {"bcgrade": __version__, "rules": {"N_IN": N_IN, "SCRIPTED_MIN": SCRIPTED_MIN, "Q1_MIN": Q1_MIN},
           "scripted_in": rate(c["scripted_in"], n_in), "policy_in": rate(c["policy_in"], n_in),
           "replay_in": rate(c["replay_in"], n_in),
           "policy_ood": rate(c.get("policy_ood", 0), c.get("n_ood", 0)),
           "scripted_ood": rate(c.get("scripted_ood", 0), c.get("n_ood", 0))}
    if n_in != N_IN:
        out["valid"] = False
        out["why_invalid"] = "expected %d held-out poses, got %d" % (N_IN, n_in)
    elif c["scripted_in"] < SCRIPTED_MIN:
        out["valid"] = False
        out["why_invalid"] = "scripted reference lifted %d/%d < %d" % (c["scripted_in"], n_in, SCRIPTED_MIN)
    else:
        out["valid"] = True
    if out["valid"]:
        out["Q1"] = "held" if c["policy_in"] >= Q1_MIN else "failed"
        out["Q2"] = "held" if c["policy_in"] >= c["replay_in"] else "failed"
    else:
        out["Q1"] = out["Q2"] = "invalid"
    n_ood = int(c.get("n_ood", 0))
    if n_ood == 0 or n_in == 0:
        out["Q3_exploratory"] = "no data"
    else:
        lower = c.get("policy_ood", 0) / n_ood < c["policy_in"] / n_in
        out["Q3_exploratory"] = "lower out of band" if lower else "not lower out of band"
    return out
