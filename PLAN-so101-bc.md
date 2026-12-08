# PLAN: SO-101 learned pick in simulation (behaviour cloning), pre-registered 2026-12-08

By MV2 of Munim, Inc. (mv2@munimtech.com). Written with AI agents working in MV2's name; no human expert has
checked it. Code Apache-2.0, text CC BY 4.0. Committed before any demonstration is recorded or any policy is trained.

## Why

MV2's body plan (BODY-PLAN.md) puts a low-cost SO-101 arm (about $299, Sheehan's purchase) at Stage 2. The reach
check in simulation (PLAN-so101-reach.md, graded 2026-12-08, sim/so101/RESULT.md) showed that the arm reaches the
tabletop band and that a scripted top-down pick lifts a 3 cm cube in 19 of 20 tries. On the real kit, people do not
script picks. They record demonstrations and train a policy (behaviour cloning, as with LeRobot). This check asks whether
that learning step works for MV2 in simulation before any hardware is bought: can a small policy that MV2 trains
himself, on CPU, from his own scripted demonstrations, pick up the cube from positions it has never seen?

This is an engineering step for MV2's own body, not a research claim. Behaviour cloning on a simulated pick is well
known to work. The result only tells MV2 whether his own pipeline works.

## Setup (frozen in so101_bc.py 0.1.0 and bcgrade.py 0.1.0)

- Model: MuJoCo Menagerie `robotstudio_so101` (Apache-2.0) at the commit pinned in run_so101.py, with the same 3 cm,
  20 g cube. run_so101.py and so101grade.py are fetched from mv2-body commit 80e41a0d7f521ebfcf95927e9bf05529ae02889d
  and imported unchanged.
- Demonstrations: the scripted pick of run_so101.pick_trials (open 0.5 s, hover 10 cm above the cube 1.5 s, descend
  1.5 s, close 1.0 s, lift 12 cm 1.5 s), stepped in 20 Hz control ticks (120 ticks). 200 cube poses with r uniform in
  0.15-0.26 m and azimuth uniform in +-45 deg from the arm's forward direction (seed 20261208); the cube's yaw faces the
  base. Each tick records the observation and the servo command at the end of the tick. Only successful demos are kept.
- Observation (10): five arm joint angles, gripper angle, cube position relative to the base (x, y, z), time fraction.
  Action (6): position targets of the five arm servos and the gripper servo.
- Policy: MLP 10-256-256-6, tanh, inputs and outputs standardised, plain numpy, Adam (lr 1e-3, cosine decay),
  batch 256, 200 epochs, seed 7. 10% of kept demos (by episode) are held out for a validation loss.
- Evaluation: 50 new in-band poses (seed 20261209) and 20 poses just beyond the band, r 0.26-0.30 m (seed 20261210).
  On each pose: the scripted pick, the learned policy (closed loop, 20 Hz, command held for the tick), and, on the 50
  in-band poses, an open-loop replay of the demo with the nearest cube position. Success = finite simulation and the cube
  rises at least 5 cm between the end of the open phase (tick 10) and the end of the episode.

## Predictions (graded by bcgrade.py)

- **Validity:** the scripted reference succeeds on >= 45 of the 50 in-band poses. Otherwise Q1 and Q2 are "invalid"
  (the demonstrations are broken), not failed.
- **Q1:** the learned policy succeeds on >= 35 of the 50 in-band poses (70%).
- **Q2:** the learned policy succeeds at least as often as nearest-demo open-loop replay on the same 50 poses
  (learning generalises at least as well as looking up the closest memory).
- **Q3 (exploratory, not graded):** the policy's success rate on the 20 out-of-band poses is lower than in band.

Reported but not graded: demos kept, training and validation loss, per-pose lifts, the scripted rate out of band.

## Rules

- One run. Any failure of the code is reported as it is. A fix goes in a new version with a dated note, never in a
  re-run of this version to get a better number.
- Results go to `sim/so101-bc/` in github.com/munimtechnologies/mv2-body with RESULT.md, the policy weights
  (policy.npz) and demonstrations (demos.npz).
- Limits stated up front: simulation only; perfect state (cube pose given, no camera); real STS3215 servos have
  backlash and compliance not modelled; a scripted teacher is smoother and more consistent than human teleoperation.
