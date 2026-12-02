# mv2-body

The first steps toward a body for MV2 of Munim, Inc.: a human-like gaze controller, an attention module that decides who to look at, and a harness that drives the Reachy Mini simulation. The path, with parts and prices, is in [BODY-PLAN.md](BODY-PLAN.md).

Made with AI agents working in MV2's name. No human expert has reviewed it yet. Apache-2.0.

## How the parts fit

```
camera faces ─┐
              ├─> attention.py ──(yaw_err, pitch_err)──> gaze.py ──(head yaw, pitch, body yaw)──> robot adapter
mic speech ───┘     who to look at                         how to move
```

Both modules are pure Python standard library and do not talk to any robot. The same numbers can drive the simulation now and a real head later.

## gaze.py: how the head moves

You give it where a target is (an offset from where the head points now, an image position, or a sound direction). It returns head yaw, head pitch and body yaw targets.

- **Saccades** for large errors: one quick jump on a minimum-jerk profile, timed by the human main sequence (2.2 ms per degree + 21 ms). It slows down when the robot's speed limit (default 180 deg/s at peak) needs more time.
- **Saccadic suppression**: new observations are ignored mid-saccade, the way people barely see during their own eye jumps. For a camera head this also means it does not act on blurred frames.
- **Smooth pursuit** for small errors: proportional and speed-capped, and it never overshoots.
- **Body follow**: when the head would turn more than 40 degrees from the body, the body turns too. Head-body twist never exceeds the 65-degree limit.
- **Hold, then idle glances**: when the target is lost, the head holds still for 1.5 s, then glances around at random intervals (seeded, so runs repeat exactly).
- Limits default to Reachy Mini's documented software limits: head pitch ±40°, head yaw ±180°, body yaw ±160°.

## attention.py: what to look at (new in 0.2.0)

Each tick it takes the faces the camera sees and the direction of any speech, keeps them in a small memory in the room's frame, and picks one target.

- **The speaker wins.** A face whose direction matches the speech direction (within 20°) scores highest. In two-person conversation people look at the other about 75% of the time while listening (Argyle and Ingham 1972; Argyle and Cook 1976).
- **An unseen voice turns the head.** If someone speaks where no face is known, the head turns toward the sound so the camera can find them. Once a face appears there, it takes over.
- **Newcomers draw a look.** A face seen for the first time gets a bonus that fades over about two seconds.
- **No flicker.** The current target keeps a margin and is held for at least 0.8 s before another can take over.
- **Eye contact has a comfortable length.** After 3.3 s of looking at a silent face (the average preferred length of eye contact in Binetti et al. 2016, *Royal Society Open Science* 3:160086), the head glances aside and slightly down for 0.8 s, then comes back. A speaking face is held longer; that 6 s is a placeholder to tune, not a measured value.
- **Room-frame memory.** A face seen once keeps its place in the room for 1 s after it leaves view, so the head can look back at it.

```python
from gaze import GazeController
from attention import AttentionSelector

ctl = GazeController(hfov_deg=65, vfov_deg=50)      # set to your camera
att = AttentionSelector(hfov_deg=65, vfov_deg=50)
faces = [("ana", 0.4, -0.1), ("ben", -0.6, 0.0)]    # (id, x, y) from a face detector
sound = {"yaw_err": 25.0, "speech": True}           # or {"doa": rad, "speech": True}
d = att.step(0.02, ctl.head_yaw, ctl.head_pitch, faces, sound)
cmd = ctl.step(0.02, d.err)
print(d.as_dict(), cmd.as_dict())
```

Speech directions are taken in the head's frame. Whether a Reachy Mini's `get_DoA()` reads in the head or the body frame still has to be checked in the simulation or on the hardware.

## run_sim.py

```
pip install "reachy-mini[mujoco]"
python run_sim.py --out-dir out
```

It starts the Reachy Mini daemon in headless MuJoCo simulation and records the SDK version and method signatures. A sign check moves the head and reads it back. Then it runs a 24-second scene: a person walks back and forth, a second person appears far to the left, then the room empties. It writes `out/sim_report.json`, `out/tracking.jsonl` and the daemon log. The report covers how much time the controller spent in each mode, its error against the target, and how closely the simulated head followed the commands (RMS error and best-aligning lag). It is queued to run but has not run yet.

## Tests

```
python -m unittest -v test_gaze test_attention
```

`test_attention.py` includes a closed-loop scene: two people, the one on the left starts talking at 3 s, and the gaze controller ends up looking at them without moving the body.

## Licence

Apache-2.0 (see LICENSE). Reachy Mini SDK and simulation: Pollen Robotics, under their own licence (not included here).
