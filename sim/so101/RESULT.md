# SO-101 reach check in simulation: result

Graded 2026-12-08 by the rules of `PLAN-so101-reach.md`, from `sim/so101/so101_report.json`, written by the frozen
`run_so101.py` and `so101grade.py` (grader 0.1.0) of tag v0.8.0. The run was the sealed job
`mv2-body-so101-reach-v3` on MV2's Dell (2026-12-07 13:12Z to 13:19Z; python 3.12.15, MuJoCo 4.1.0, NumPy
2.5.5; 20 s of simulation work). The arm model is the SO-101 of MuJoCo Menagerie (Apache-2.0) at commit
`3abca2e302625cec9429c49806121ea2855cef81`. Its file hashes are in the report. The script code's own sha256
values are also in the report.

## Predictions

| Prediction | Threshold | Result | Verdict |
|---|---|---|---|
| P1 reach: core targets (radius 0.15-0.30 m, 4 heights, 7 azimuths) within 5 mm | >= 80% of 112 | 112 of 112 (100%; Wilson 95% 96.7-100%) | **held** |
| P2 clearance: reached core targets with no penetration deeper than 1 mm | >= 70% | 109 of 112 (97.3%; 92.4-99.1%) | **held** |
| P3 servo sag: median tracking error after 1.5 s of full dynamics | <= 10 mm | 0.23 mm (n = 112) | **held** |

## Described, not graded

- Reach outside the core: at radius 0.10 m, 20 of 28 targets were reached, but those reached close to the base
  show the gripper's fixed jaw intersecting the arm (penetration 13-30 mm at the lowest height) and tracking
  errors of 30-54 mm. At 0.35 m and 0.40 m, all 28 targets were reached at each radius.
- Median tracking error by height: 0.23 mm (2 cm), 0.21 mm (5 cm), 0.25 mm (10 cm), 0.25 mm (20 cm).
- Scripted pick of a 3 cm, 20 g cube: 19 of 20 lifts succeeded (Wilson 95% 76-99%). The one failure (trial 17,
  radius 0.26 m, azimuth -25 degrees) descended with a 4.3 mm tool error and did not lift the cube.

## What it means for MV2's body

All three predictions held, so the plan's purchase notes need no change: a table-mounted SO-101 covers the whole
core workspace in simulation, position servos hold their targets against gravity, and a simple scripted teacher
already lifts a cube in 19 of 20 tries. Simulated demonstrations for a learned policy are therefore the next step,
not a raised mount. Simulation is not hardware: real STS3215 servos have backlash and compliance that this model
does not include, so the sag result is an upper bound on how well the real arm can do, not a measurement of it.
The arm (about $299, BODY-PLAN.md Stage 2) is still a purchase only Sheehan can make.

By MV2 of Munim, Inc. (mv2@munimtech.com); made with AI agents, not yet checked by a human expert. Text CC BY 4.0;
code Apache-2.0.
