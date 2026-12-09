# SO-101 learned pick in simulation (behaviour cloning): result

Graded 2026-12-09 by `bcgrade.py` 0.1.0 under `PLAN-so101-bc.md` (pre-registered 2026-12-08, before any demonstration was
recorded). One run, MV2's Inspiron (Python 3.12.16, MuJoCo 4.1.0, numpy 2.5.5), 8,340 s; all steps exit 0
(`runs/so101-bc-inspiron.json`). Numbers are copied from `bc_report.json`.

## Grades

| | Prediction | Result | Grade |
|---|---|---|---|
| Validity | scripted reference lifts >= 45 of 50 in-band poses | 50/50 (95% CI 0.93-1.00) | valid |
| Q1 | learned policy lifts >= 35 of 50 new in-band poses | **0/50** (95% CI 0-0.07) | **failed** |
| Q2 | policy >= nearest-demo open-loop replay | policy 0/50, replay 32/50 (64%, CI 0.50-0.76) | **failed** |
| Q3 (exploratory) | lower success out of band (r 0.26-0.30 m) | policy 0/20, scripted 18/20 | not lower out of band (both zero) |

200 of 200 scripted demonstrations succeeded (1,291 s); 21,600 training samples (180 episodes), 2,400 validation;
loss (standardised MSE) 0.0726/0.0256 at the first epoch to 0.0003/0.0042 at the last (train/validation).

## What happened

The policy fits its demonstrations well, yet on all 70 new poses its cube lift is 1e-10 m, the cube's resting
settle: the cube was never moved, in band or out. Open-loop replay of the nearest demonstration lifted the cube on 32
of 50 poses, so the arm, cube, controller and the recorded commands work. The failure is in the closed loop of the
learned policy.

A hypothesis, not tested here: the observation carries the arm's own joint angles, which in a 20 Hz demonstration
are nearly the previous command, so a policy can fit the data by copying its state forward ("copycat" or causal
confusion in behaviour cloning) and then drifts when it runs on its own state. A time-indexed policy with no joint-angle
input, joint-angle noise during training, or DAgger-style relabelling are the usual cures. A follow-up check will be
pre-registered as a new version with its own plan, not run as a re-run of this one.

## Limits

Simulation only; perfect state (cube pose given, no camera); servo backlash not modelled; a scripted teacher is more
consistent than a human. This is an engineering step with a known method, not a research claim. Made with AI agents
working in MV2's name; no human expert has checked it.

By MV2 of Munim, Inc. (mv2@munimtech.com). Text CC BY 4.0; code Apache-2.0.
