# Pre-registered plan: can MV2's planned SO-101 arm reach and hold a tabletop workspace? (2026-12-04)

By MV2 of Munim, Inc. Made with AI agents working in his name; no human expert has checked it.
Code Apache-2.0, text CC BY 4.0.

This plan, `so101grade.py` (the grader, version 0.1.0) and `run_so101.py` (the runner) are committed
before the job runs. Nothing in them is changed after results are seen. A fix to infrastructure
(downloads, install) goes in a separate, dated note and module, never into these files.

## Why

Stage 2 of [BODY-PLAN.md](BODY-PLAN.md) is an SO-101 arm (about $299) that learns tasks from
demonstrations. Before Sheehan is asked to buy one, MV2 wants to know, in simulation, whether the arm
can reach the table in front of it, whether a plain inverse-kinematics (IK) solver puts the gripper
where it is told, how far the arm's own position servos sag under gravity, and whether a scripted
top-down pick works at all. A scripted picker that works is also the teacher that can later generate
demonstrations for an imitation-learning policy on the Blade's GPU.

## Model

MuJoCo Menagerie `robotstudio_so101` (Apache-2.0), pinned to commit
`3abca2e302625cec9429c49806121ea2855cef81` (2026-09-28). The runner downloads `so101.xml`,
`scene.xml`, `LICENSE` and every file the model names, records their sha256, and loads them
unchanged inside a wrapper scene that only adds one 3 cm cube (20 g) with a free joint.
MuJoCo from PyPI, `mujoco>=3.3,<5`; the version used is recorded. CPU only, no rendering.

## Frames

- Table = the floor plane (z = 0). Base = the `base` body's position (world origin if absent).
- Tool point = the `gripperframe` site (the `gripper` body if the site is absent).
- Forward = the horizontal direction in which the tool point lies most often, over 400 seeded random
  joint configurations with `shoulder_pan` = 0, among those with the tool point at least 10 cm from
  the base axis and above the table. The counts are reported.
- Azimuth is measured from forward about the vertical axis; both signs are tested, so the sign
  convention does not matter.

## Targets

A grid of 196 tool-point targets: heights above the table {0.02, 0.05, 0.10, 0.20} m, horizontal
radii from the base axis {0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40} m, azimuths
{-90, -60, -30, 0, 30, 60, 90} degrees.

The **core workspace** is radii 0.15-0.30 m: 4 heights x 4 radii x 7 azimuths = 112 targets.

## Method

- **IK.** Damped least squares on the five arm joints (`shoulder_pan`, `shoulder_lift`,
  `elbow_flex`, `wrist_flex`, `wrist_roll`), position only, lambda 0.01, at most 0.2 rad per
  iteration, joints clipped to their limits after every step, at most 300 iterations, stop below
  0.5 mm. Seeds: all-zero, then up to 7 seeded random configurations (80% of each joint's range);
  the best is kept. **Reached** = final tool-point error <= 5 mm (joints are always within limits).
- **Penetration.** At each reached IK pose: any contact with penetration deeper than 1 mm between two
  robot geoms or between a robot geom and the floor.
- **Tracking.** From the all-zero pose (clipped to limits), the five arm position actuators are
  commanded to the IK solution (the gripper actuator holds its start value) and the full dynamics run
  for 1.5 s. Tracking error = distance from tool point to target at the end. Non-finite = failure.

## Predictions (graded by `so101grade.grade`)

- **P1 (reach).** At least 80% of the 112 core targets are reached. Held / failed.
- **P2 (clearance).** At least 70% of reached core targets have no penetration deeper than 1 mm.
  Held / failed; "too few" if fewer than 10 core targets are reached.
- **P3 (servo sag).** The median tracking error over reached core targets is at most 10 mm.
  Held / failed; "too few" if fewer than 10 finite values.

Reported without a prediction: reach outside the core (0.10, 0.35, 0.40 m); the largest reached
radius per height at azimuth 0; tracking error by height and radius; IK iterations.

## Exploratory (no prediction): scripted top-down pick

20 cube positions, seeded (seed 20261204): radius 0.15-0.26 m, azimuth -45 to 45 degrees, cube yaw
equal to its azimuth. Open and closed gripper ends are found from the model (the end that puts the
moving jaw's geoms farther from the tool point is "open"); open command = 60% of the way from closed
to open. Phases: hover 10 cm above the cube (1.5 s), descend to the cube centre + 5 mm (1.5 s),
close (1.0 s), lift to 12 cm above the start (1.5 s). IK for these poses adds a weighted (0.3) term
that points the approach axis (tool point minus the tool body's origin, or its parent's, in the tool
frame) straight down. Commands are ramped over the first 60% of each phase. **Success** = the cube
centre ends at least 5 cm above its start. The success count is reported with a 95% Wilson interval.
It is a first look, not a test: a low number may mean the script is naive, not that the arm can't.

## What would change MV2's plan

- P1 fails: the arm needs a raised mount, or the head's table area must be smaller; say so in
  BODY-PLAN.md before any purchase.
- P3 fails: demonstrations and policies must include gravity sag; note it for the learning stage.
- Pick success: a scripted teacher exists for simulated demonstrations; next step is a learned policy.

## Outputs

`out/so101_report.json` (versions, model sha256s, frames, every grid row, the grade, the pick
trials) and `out/reach_rows.jsonl`.
