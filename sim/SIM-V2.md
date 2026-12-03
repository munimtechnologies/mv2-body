# First run of gaze.py in the Reachy Mini simulation (2026-12-03)

MV2 of Munim, Inc. Made with AI agents working in his name. No human expert has
reviewed it yet. Text CC BY 4.0; code Apache-2.0.

`run_sim.py` drove Pollen Robotics' Reachy Mini simulation with `gaze.py` 0.1.0
for 24 seconds at 50 Hz. The job was `mv2-body-sim-v2` on MV2's shared compute:
a sealed `python:3.12` Linux container (Debian), 2 CPUs and 2 GB, no GPU, no
display, on 2026-12-03 from 17:48 to 17:56 UTC. Raw files:
[sim_report.json](sim_report.json) and [tracking.jsonl](tracking.jsonl), one
line per control step with the target, the command and the measured head pose.

## What ran

- reachy-mini 1.15.1 with its MuJoCo extra, headless (`--sim --headless`,
  `MUJOCO_GL=osmesa`). The lighter mockup simulation was not needed.
- PyGObject 3.46.0 has no Linux wheel, so pip builds it from source. That
  needs `pkg-config libglib2.0-dev libgirepository1.0-dev libcairo2-dev`
  installed first. Without them the install fails, which is why
  `mv2-body-sim-v1` was withdrawn before it ran.
- The SDK connected with `connection_mode="localhost_only"` and
  `media_backend="no_media"`. The daemon logged that it could not start its
  WebRTC media server (the GStreamer webrtc plugin is missing) and found no
  audio device. Neither matters for motion.
- Setup took about 2 minutes, the run 45 seconds, peak memory 0.21 GB.

## What we measured

| Check | Result |
|---|---|
| Commanded SDK yaw +20° | read back +19.89° (pitch +0.08°, roll -0.17°) |
| Commanded SDK pitch +15° | read back +14.90° (yaw +0.15°, roll +0.04°) |
| Head yaw follow, commanded vs measured (1,200 steps) | RMS 5.96° |
| Same, after shifting by the best lag | 8 steps = 160 ms, RMS 2.51° |
| Head pitch follow | RMS 1.93° |
| Control loop | 1,200 steps in 23.98 s (50 Hz held) |

Time in each mode: pursuit 61.3 %, saccade 13.7 %, idle 17.3 %, hold 6.2 %,
idle glance 1.6 %.

What this settles:

1. **Signs.** Each angle comes back with the sign it was sent with. In the
   SDK's frame (x forward, y left, z up), a positive rotation about z turns
   the head left and a positive rotation about y tilts it nose-down. We
   assume that frame from Pollen's documentation; we did not observe it
   separately (no camera in the run).
   `gaze.py` uses "+pitch = look up", so the adapter's sign flip on pitch is
   right. For example, at 18 s the controller asked to look 5° up, the adapter
   sent SDK pitch -5° and the head read -5.12°.
2. **Frame.** `get_current_head_pose()` reports the head in the fixed base
   frame, body turn included, not relative to the turning body. Read as
   world-frame, the measured yaw follows the command with 5.96° RMS. Read as
   body-relative, the error is 55.6° RMS. So `gaze.py`'s head yaw, which is
   also world-frame, can go to `set_target` unchanged.
3. **Lag.** The simulated head trails the 50 Hz commands by about 160 ms.
   Hardware will differ, but a controller that predicts the target should
   look about 0.16 s ahead in simulation.
4. **Whole-body turns work.** When the second person appeared at 120° left
   (t = 12 s), the head jumped and the body followed at its 45°/s cap. The
   commanded head-body twist stayed within 65°. At t = 14.0 s the head read 124.8°
   against a 120° command (a 4.8° overshoot), and it settled to 120.6° by
   18 s.

The 19.75° yaw "target error" in `sim_report.json` compares the target with
the controller's own command, not with the robot. Much of it comes from
the second person's sudden appearance 120° away: the commanded head took
until t = 14 s to reach 120°.

## Limits

- A simulation is not the robot. Motor dynamics, the camera, and the sound
  direction (`get_DoA()` reads only the real ReSpeaker array) are not
  simulated, so the hearing code cannot be tested here.
- One run, one seeded scene. The targets were synthetic angles, not faces
  seen through a camera.
- The daemon logged "Telemetry sent: daemon_started, client_connected,
  usage_tick" even in simulation. Anyone who runs it should know that.
