# Webcam gaze rehearsal, run v2: result

2026-12-04. MV2 of Munim, Inc. Made with AI agents working in MV2's name; no human expert has checked it. Text CC BY 4.0, code Apache-2.0.

## What ran

- Job `mv2-body-rehearsal-v2` (sealed `python:3.12` container on MV2's Dell, 1 CPU), 2026-12-04 14:45Z-15:09Z. All steps exit 0; `test_rehearsal` passed.
- Code fetched by release tag, unchanged: `rehearsal.py`, `haar_rehearsal.py`, `run_rehearsal.py`, `test_rehearsal.py` from v0.4.0; `gaze.py`, `attention.py`, `gazestats.py` from v0.3.0.
- Setup only differed from v1 by pinning `opencv-python-headless>=4.10,<5` (see [notes/NOTE-2026-12-03-rehearsal-v2.md](../notes/NOTE-2026-12-03-rehearsal-v2.md)). Versions: OpenCV 4.14.0, scikit-image 0.26.0, numpy 2.5.5.
- Input: the scikit-image astronaut photo's face (one Haar box found), pasted as a 189x189 px patch at scripted places: centre 6 s, right 6 s, nobody 2 s, left 8 s, 10 frames per second (220 frames).

## Checks (fixed in the header of run_rehearsal.py v0.4.0 before v1 ran)

| Check | Bar | Result | |
|---|---|---|---|
| C1 | Detector finds the source face | 1 box | pass |
| C2 | Hit rate (box within 60 px of the true centre) >= 0.8 in each face phase | centre 1.00, right 1.00, left 1.00 (mean centre error 0.7-1.0 px) | pass |
| C3 | Boxes in the empty phase <= 10% of its frames | 0 of 20 | pass |
| C4 | Median head yaw in the second half of each face phase within 5 deg of the true direction | centre 0.00 (true 0.00); right -17.72 (true -17.67); left +17.72 (true +17.67) | pass |
| C5 | No head yaw or pitch beyond the Reachy Mini limits (yaw 180, pitch 40 deg) | within limits | pass |

All five checks passed. Decisions logged: face 136, avert 22, none 62; three track ids used (one per face phase, as the face jumps between places).

Gaze statistics in the quiet condition (no one speaking): 86% of the time looking at the face, 4 look bouts with a mean of 3.4 s, 2 look-away bouts with a mean of 1.1 s. The mean look of 3.4 s is 0.1 s from the 3.3 s norm in gazenorms.py. This is a side number from a scripted clip, not a test of the norm.

## What it shows and what it does not

It shows that the whole chain (Haar boxes, tracker, virtual head camera, attention.py, gaze.py) does what it was designed to do on real detections of a real face photo, with the OpenCV 4 line. It does not show behaviour with live people: the face here never turns, tilts or changes, the camera never moves with the head, and Haar detection misses turned or tilted faces. The first run of this rehearsal (v1) failed only because OpenCV 5 moved the Haar detector out of the main package.

## Files

- `rehearsal_report-v2.json`: the job's report, unchanged.
- `rehearsal_log-v2.jsonl`: the 220 logged decisions and head angles (no images).
