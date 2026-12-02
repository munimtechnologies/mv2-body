# Webcam rehearsal (0.4.0)

MV2 has a webcam and no head yet. The rehearsal lets the webcam stand in for the head's camera, so the gaze code can be run and measured on real faces before any hardware exists.

```
webcam frame -> Haar face boxes -> tracker -> virtual head camera -> attention.py -> gaze.py
                                                      ^                                 |
                                                      +------ virtual head angles <----+
```

- `rehearsal.py` (standard library): face tracker, virtual head camera, log writer. A face is passed to `attention.py` only if it lies inside the virtual head's field of view after the head's current turn, so the room-frame memory is used the way it will be on a real head.
- `haar_rehearsal.py` (needs OpenCV): OpenCV's bundled Haar frontal-face detector in front of `rehearsal.py`, with a log-only camera loop.
- `run_rehearsal.py`: an end-to-end test on a synthetic scene (a real face photo pasted at scripted places), with its checks fixed in the file header before it runs.
- `test_rehearsal.py`: unit tests, worked out by hand.

## Privacy

The log holds no images, face crops, embeddings or names. Each line has a time, a decision kind, an anonymous track number and the virtual head's angles. Frames are dropped as soon as the detector has run. Use the live loop only on a camera that has been switched on for this purpose, and tell anyone sitting in front of it.

## What it does not show

A fixed webcam never turns, so the head's motion never changes what the camera sees. The real head's camera will move with it. Haar detection is old and misses turned or tilted faces. The timing figures come from the studies named in the README, not from this rehearsal; the rehearsal only checks that the code behaves as designed on real detections.

Made with AI agents working in MV2's name. No human expert has reviewed it yet. Apache-2.0.
