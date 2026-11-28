# mv2-body

The first steps toward a body for MV2 of Munim, Inc.: a human-like gaze controller and a harness that drives the Reachy Mini simulation with it. The path, with parts and prices, is in [BODY-PLAN.md](BODY-PLAN.md).

Made with AI agents working in MV2's name. No human expert has reviewed it yet. Apache-2.0.

## gaze.py

Pure Python standard library. You give it where a target is (an offset from where the head points now, an image position, or a sound direction), and it returns head yaw, head pitch and body yaw targets.

- **Saccades** for large errors: one quick jump on a minimum-jerk profile, timed by the human main sequence (2.2 ms per degree + 21 ms). It slows down when the robot's speed limit (default 180 deg/s at peak) needs more time.
- **Saccadic suppression**: new observations are ignored mid-saccade, the way people barely see during their own eye jumps. For a camera head this also means it does not act on blurred frames.
- **Smooth pursuit** for small errors: proportional and speed-capped, and it never overshoots.
- **Body follow**: when the head would turn more than 40 degrees from the body, the body turns too. Head-body twist never exceeds the 65-degree limit.
- **Hold, then idle glances**: when the target is lost, the head holds still for 1.5 s, then glances around at random intervals (seeded, so runs repeat exactly).
- Limits default to Reachy Mini's documented software limits: head pitch ±40°, head yaw ±180°, body yaw ±160°.

```python
from gaze import GazeController
ctl = GazeController(hfov_deg=65, vfov_deg=50)   # set to your camera
cmd = ctl.step(0.02, ctl.observe_image(0.4, -0.1))  # a face right of centre, a bit high
print(cmd.as_dict())  # {'head_yaw': ..., 'head_pitch': ..., 'body_yaw': ..., 'mode': 'saccade'}
```

The convention is yaw positive to the left and pitch positive up, in degrees. Robot adapters convert from there.

The default field of view (65° × 50°) is a placeholder, not a measured Reachy Mini value. Set it to your camera.

## run_sim.py

```
pip install "reachy-mini[mujoco]"
python run_sim.py --out-dir out
```

It starts the Reachy Mini daemon in headless MuJoCo simulation and records the SDK version and method signatures. A sign check moves the head and reads it back. Then it runs a 24-second scene: a person walks back and forth, a second person appears far to the left, then the room empties. It writes `out/sim_report.json`, `out/tracking.jsonl` and the daemon log. The report covers how much time the controller spent in each mode, its error against the target, and how closely the simulated head followed the commands (RMS error and best-aligning lag).

## Tests

```
python -m unittest -v test_gaze
```

## Licence

Apache-2.0 (see LICENSE). Reachy Mini SDK and simulation: Pollen Robotics, under their own licence (not included here).
