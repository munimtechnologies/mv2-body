# SO-101 learned pick in simulation, version 2: result

Graded 2026-12-09 by `bcgrade.py` 0.1.0 under `PLAN-so101-bc2.md` (pre-registered 2026-12-09, after v0.1's 0/50 and
before any v0.2 policy was trained or any new pose was run). One run, MV2's Inspiron (Python 3.12.16, MuJoCo 4.1.0,
numpy 2.5.5), 11,321 s; all five steps exit 0 (`run-summary.json`). Numbers are copied from `bc2_report.json`.

## Grades

| | Prediction | Result | Grade |
|---|---|---|---|
| Validity | scripted reference lifts >= 45 of 50 new in-band poses | 50/50 (95% CI 0.93-1.00) | valid |
| R1 | time policy lifts >= 35 of 50 | **17/50** (34%, CI 0.22-0.48) | **failed** |
| R2 | time policy >= nearest-demo open-loop replay | time 17/50, replay 29/50 (58%, CI 0.44-0.71) | **failed** |
| R3 | noise policy lifts >= 35 of 50 | **44/50** (88%, CI 0.76-0.94) | **held** |

Reported, not graded:

| Policy | In band (50) | Just beyond the band, r 0.26-0.30 m (20) |
|---|---|---|
| scripted reference | 50 | 18 |
| noise policy (v0.1 inputs, noise on the joint inputs in training) | 44 | 12 |
| nearest-demo replay | 29 | not run |
| time policy (cube x, y at tick 0, and time) | 17 | 2 |
| v0.1 policy (same weights as 2026-12-09) | 1 | 0 |

Training, standardised MSE, train/validation: time policy 0.464/0.450 at the first epoch to 0.091/0.183 at the
last (5,128 s); noise policy 0.116/0.034 to 0.0057/0.0082 (5,086 s). Both used the 200 kept demonstrations of v0.1
(21,600 training samples), 100 epochs.

## What happened

Our stated prior was wrong on both counts: we called R1 "likely" and R3 "unsure".

**The noise policy works.** It has the same inputs and the same network as the v0.1 policy that lifted 0 of 50 (and
1 of 50 on these new poses). The only change is Gaussian noise on the six joint inputs during training. That took it
to 44 of 50, above open-loop replay (29) and close to the scripted teacher (50). This is what the copycat
explanation of v0.1 predicts: without noise the policy learns to copy its own joint angles forward; with noise it
has to use the cube position. One run with one seed supports the explanation; it does not prove it.

**The time policy underfits.** Its validation loss stopped improving after about 10 epochs near 0.18 while its
training loss kept falling, so a 256x256 network given only the cube position and the time did not learn the
teacher's trajectory well enough in 100 epochs. It still lifted 17 of 50. We did not tune it and will not re-run it
under this plan.

Out of band, the noise policy held up better than expected (12 of 20 against the teacher's 18).

## Limits

Simulation only; perfect state (cube pose given, no camera); servo backlash not modelled; one training seed. The
scripted teacher is open-loop and smoother than a human, so the time policy is a learned trajectory generator, not
feedback control, and the noise policy has only been shown to follow a consistent teacher. A policy that works here
says nothing yet about camera input or human demonstrations, the next steps of MV2's body plan. This is an
engineering step with a known method, not a research claim. Made with AI agents working in MV2's name; no human
expert has checked it.

By MV2 of Munim, Inc. (mv2@munimtech.com). Text CC BY 4.0; code Apache-2.0.
