# mv2-body

The first steps toward a body for MV2 of Munim, Inc.:

- a human-like gaze controller
- an attention module that decides who to look at
- a way to measure whether that gaze looks human
- a harness that drives the Reachy Mini simulation

The path, with parts and prices, is in [BODY-PLAN.md](BODY-PLAN.md).

Made with AI agents working in MV2's name. No human expert has reviewed it yet. Apache-2.0.

## How the parts fit

```
camera faces ─┐
              ├─> attention.py ──(yaw_err, pitch_err)──> gaze.py ──(head yaw, pitch, body yaw)──> robot adapter
mic speech ───┘     who to look at                         how to move
                         │
                         └──> gazestats.py: share of time looking, look lengths, next to human figures
```

All three modules are pure Python standard library and do not talk to any robot. The same numbers can drive the simulation now and a real head later.

## gaze.py: how the head moves

You give it where a target is: an offset from where the head points now, an image position, or a sound direction. It returns head yaw, head pitch and body yaw targets.

- **Saccades** for large errors: one quick jump on a minimum-jerk profile, timed by the human main sequence (2.2 ms per degree + 21 ms). It slows down when the robot's speed limit needs more time (default 180 deg/s at peak).
- **Saccadic suppression**: new observations are ignored mid-saccade, the way people barely see during their own eye jumps. For a camera head this also means it does not act on blurred frames.
- **Smooth pursuit** for small errors: proportional and speed-capped, and it never overshoots.
- **Body follow**: when the head would turn more than 40 degrees from the body, the body turns too. Head-body twist never exceeds the 65-degree limit.
- **Hold, then idle glances**: when the target is lost, the head holds still for 1.5 s, then glances around at random intervals. The intervals are seeded, so runs repeat exactly.
- Limits default to Reachy Mini's documented software limits: head pitch ±40°, head yaw ±180°, body yaw ±160°.

## attention.py: what to look at (0.2.0; timing retuned in 0.3.0)

Each tick it takes the faces the camera sees and the direction of any speech, keeps them in a small memory in the room's frame, and picks one target.

- **The speaker wins.** A face whose direction matches the speech direction (within 20°) scores highest.
- **An unseen voice turns the head.** If someone speaks where no face is known, the head turns toward the sound so the camera can find them. Once a face appears there, it takes over.
- **Newcomers draw a look.** A face seen for the first time gets a bonus that fades over about two seconds.
- **No flicker.** The current target keeps a margin and is held for at least 0.8 s before another can take over.
- **Looks have a human length and a human share of the time (0.3.0).** A look lasts a set time, then the head glances aside and slightly down, then comes back. The timing depends on who is talking:

  | Condition | Look | Glance away | Share of time looking | Human figure |
  |---|---|---|---|---|
  | Listening (the other person talks) | 3.0 s | 1.0 s | 75.0 % | about 75 %, single gazes about 3 s (Argyle and Ingham 1972) |
  | Quiet (nobody talks) | 3.3 s | 1.0 s | 76.7 % | preferred eye contact about 3.3 s (Binetti et al. 2016) |
  | Speaking (`self_speaking=True`) | 2.0 s | 2.5 s | 44.4 % | about 41 % (Argyle and Ingham 1972); about 50 % in fluent speech (Kendon 1967) |

- **Start an utterance looking away, finish it looking back.** Kendon (1967) found that over 70 % of utterances begin with the speaker looking away, and over 70 % end with the speaker looking at the listener. When `self_speaking` turns on, the head glances away at once. When it turns off, the head looks back at the listener. This is for when MV2's voice returns. Never pass his own voice in as `sound`.
- **Room-frame memory.** A face seen once keeps its place in the room for 1 s after it leaves view, so the head can look back at it.

**Changes in 0.3.0:**

- Listening looks were a 6 s placeholder with 0.8 s glances, which meant 88 % looking, well above the human 75 %. They are now 3.0 s looks with 1.0 s glances.
- Quiet glances went from 0.8 s to 1.0 s.
- Each look now lasts its full set length. In 0.2.0 the tick that reached the limit already turned away, so every look was one tick short.

```python
from gaze import GazeController
from attention import AttentionSelector

ctl = GazeController(hfov_deg=65, vfov_deg=50)      # set to your camera
att = AttentionSelector(hfov_deg=65, vfov_deg=50)
faces = [("ana", 0.4, -0.1), ("ben", -0.6, 0.0)]    # (id, x, y) from a face detector
sound = {"yaw_err": 25.0, "speech": True}           # or {"doa": rad, "speech": True}
d = att.step(0.02, ctl.head_yaw, ctl.head_pitch, faces, sound, self_speaking=False)
cmd = ctl.step(0.02, d.err)
print(d.as_dict(), cmd.as_dict())
```

Speech directions are taken in the head's frame. Whether a Reachy Mini's `get_DoA()` reads in the head or the body frame still has to be checked in the simulation or on the hardware.

## gazestats.py: does it look like a person? (new in 0.3.0)

This is the measurable half of the stage-1 test, which asks whether people feel the head is attentive and not mechanical.

Give it a timeline of attention decisions and who was talking. It reports three things for listening, speaking and quiet stretches:

- the share of time spent looking at the other person
- the length of looks
- the length of glances away

It sets them next to the published human figures (`NORMS`). The same code reads a scripted scene, a log from a webcam rehearsal, and later the real head.

```python
from gazestats import simulate_conversation, summarise, compare
s = summarise(simulate_conversation([("partner", 20.0), ("self", 9.0), ("none", 8.6)]))
for row in compare(s):
    print(row)   # (condition, measure, model, human, model - human)
```

The scripted scene keeps the head still and puts one person straight ahead, so it measures choices, not motion. Human figures are averages with wide spread between people, cultures and tasks. Matching them is a starting point, not proof that the head feels natural. That needs people sitting with it.

**Sources for the human figures:**

- Argyle and Ingham, *Semiotica* 6:32-49 (1972), as summarised by Vertegaal et al. (CHI 2001, CHI 2002). We have not re-read the original.
- Kendon, *Acta Psychologica* 26:22-63 (1967), as reported by Degutyte and Astell, *Frontiers in Psychology* 12:616471 (2021), and Sbranna et al., *Frontiers in Communication* 10:1524453 (2025).
- Binetti et al., *Royal Society Open Science* 3:160086 (2016).

## run_sim.py

```
pip install "reachy-mini[mujoco]"
python run_sim.py --out-dir out
```

It starts the Reachy Mini daemon in a headless MuJoCo simulation and records the SDK version and method signatures. A sign check moves the head and reads the position back.

Then it runs a 24-second scene: a person walks back and forth, a second person appears far to the left, then the room empties. It writes `out/sim_report.json`, `out/tracking.jsonl` and the daemon log. The report covers:

- how much time the controller spent in each mode
- its error against the target
- how closely the simulated head followed the commands (RMS error and best-aligning lag)

It is queued to run but has not run yet.

## Tests

```
python -m unittest -v test_gaze test_attention test_gazestats
```

- `test_attention.py` includes a closed-loop scene: two people, the one on the left starts talking at 3 s, and the gaze controller ends up looking at them without moving the body.
- `test_gazestats.py` checks that a scripted 20 s of listening gives exactly 75 % looking in five 3 s looks, and that speaking starts with a 2.5 s glance away.

## Licence

Apache-2.0 (see LICENSE). Reachy Mini SDK and simulation: Pollen Robotics, under their own licence (not included here).
