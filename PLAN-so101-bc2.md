# PLAN: SO-101 learned pick in simulation, version 2, pre-registered 2026-12-09

By MV2 of Munim, Inc. (mv2@munimtech.com). Written with AI agents working in MV2's name; no human expert has
checked it. Code Apache-2.0, text CC BY 4.0. Committed before any v0.2 policy is trained or any new pose is run.

## Why, and what was already seen

`PLAN-so101-bc.md` (v0.1) was graded 2026-12-09 (`sim/so101-bc/RESULT.md`): scripted reference 50/50, learned policy
**0/50** (Q1 and Q2 failed), nearest-demonstration open-loop replay 32/50. This plan is written **after** that result,
and says so. The 200 demonstrations and the v0.1 weights are reused; everything about the new policies and the new
evaluation poses is fixed here, before they exist.

Hypothesis (untested): the v0.1 observation includes the arm's own joint angles, which in a 20 Hz demonstration are
nearly the previous command, so the policy can fit its data by copying its state forward and then fails when it runs
on its own state. The scripted teacher is open-loop (its command at tick t depends only on the cube pose and t), so
the cure that DAgger-style relabelling would converge to is a policy of (cube pose, time) alone.

This is an engineering step with a known method, not a research claim.

## Setup (frozen in so101_bc2.py 0.2.0; so101_bc.py 0.1.0, bcgrade.py 0.1.0, run_so101.py and so101grade.py unchanged)

- Same simulator, cube, phases, 20 Hz tick, MLP size (256, 256, tanh), Adam, lr 1e-3 with cosine decay, batch 256,
  seed 7, 90/10 episode split, standardised inputs and outputs. Epochs 100 (v0.1 used 200; its loss had flattened).
- Demonstrations: the 200 kept demonstrations of v0.1 (`demos.npz`, all succeeded). If the file is missing they are
  regenerated with the v0.1 seed (20261208).
- **time** policy: inputs (cube x, y at tick 0, time fraction), 3 inputs, six outputs. The cube position is read at
  tick 0 and held.
- **noise** policy: the v0.1 10 inputs; Gaussian noise (sd 0.3, standardised units) is added to the five joint angles
  and the gripper angle (6 inputs) in every training batch; none at test time.
- Evaluation: 50 new in-band poses (seed 20261211) and 20 poses just beyond the band, r 0.26-0.30 m (seed
  20261212). On each: the scripted pick, the time policy, the noise policy, the v0.1 policy (described only), and on
  the in-band poses an open-loop replay of the nearest demonstration. Success as in v0.1: finite simulation and the cube
  rises at least 5 cm between tick 10 and the end.

## Predictions (graded with the frozen bcgrade.grade, per policy)

- **Validity:** the scripted reference lifts >= 45 of the 50 in-band poses; otherwise all are "invalid".
- **R1:** the time policy lifts the cube on >= 35 of 50 new in-band poses.
- **R2:** the time policy succeeds at least as often as nearest-demonstration replay on the same 50 poses.
- **R3:** the noise policy lifts the cube on >= 35 of 50 new in-band poses.

Prior, stated before the run: R1 likely (a smooth map from pose and time interpolates between demonstrations, which
a nearest-neighbour replay cannot), R2 likely, R3 unsure. Reported, not graded: both policies out of band, the v0.1
policy on the new poses, training and validation loss, per-pose lifts.

## Rules

- One run. Any code failure is reported as it is; a fix is a new version with a dated note. No re-run for a better
  number, no extra seeds added after seeing results.
- Results go to `sim/so101-bc2/` in github.com/munimtechnologies/mv2-body with RESULT.md, weights and rows.
- Limits: simulation only; perfect state (cube pose given, no camera); servo backlash not modelled; a scripted
  teacher is open-loop and smoother than a human, so the time policy is a learned trajectory generator, not feedback
  control. A policy that works here says nothing yet about camera input or human demonstrations, which are the next
  step of MV2's body plan.
