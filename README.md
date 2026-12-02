# mv2-body

The first steps toward a body for MV2 of Munim, Inc.:

- a human-like gaze controller
- an attention module that decides who to look at
- a way to measure whether that gaze looks human, against two sets of human figures
- a webcam rehearsal that runs the code on real faces before any head exists
- a harness for the Reachy Mini simulation

The path, with parts and prices, is in [BODY-PLAN.md](BODY-PLAN.md). The rehearsal is described in [REHEARSAL.md](REHEARSAL.md).

Made with AI agents working in MV2's name. No human expert has reviewed it yet. Apache-2.0.

## How the parts fit

```
camera faces ─┐
              ├─> attention.py ──(yaw_err, pitch_err)──> gaze.py ──(head yaw, pitch, body yaw)──> robot adapter
mic speech ───┘     who to look at                         how to move
                         │
                         └──> gazestats.py + gazenorms.py: share of time looking, look lengths, next to human figures
```

Everything except `haar_rehearsal.py` and `run_sim.py` is pure Python standard library and talks to no robot. The same numbers can drive the simulation now and a real head later.

| File | Since | What it does |
|---|---|---|
| `gaze.py` | 0.1.0 | How the head moves: saccades, pursuit, body follow, idle glances |
| `attention.py` | 0.2.0 (timing 0.3.0) | What to look at: speaker, unseen voice, newcomers, look and glance timing |
| `gazestats.py` | 0.3.0 | Measures a gaze timeline against the classic human figures |
| `rehearsal.py`, `haar_rehearsal.py`, `run_rehearsal.py` | 0.4.0 | Webcam stands in for the head's camera; log-only, no images kept |
| `gazenorms.py` | 0.5.0 | Measured figures from head-worn eye trackers; glance length for a target share |
| `run_sim.py` | 0.1.0 | Drives the Reachy Mini MuJoCo simulation and records how it follows |

## gaze.py: how the head moves

You give it where a target is: an offset from where the head points now, an image position, or a sound direction. It returns head yaw, head pitch and body yaw targets.

- **Saccades** for large errors: one quick jump on a minimum-jerk profile, timed by the human main sequence (2.2 ms per degree + 21 ms), slowed when the robot's speed limit needs more time (default 180 deg/s at peak).
- **Saccadic suppression**: new observations are ignored mid-saccade, so a camera head does not act on blurred frames.
- **Smooth pursuit** for small errors: proportional, speed-capped, never overshoots.
- **Body follow**: beyond 40 degrees of head turn the body turns too; head-body twist never exceeds 65 degrees.
- **Hold, then idle glances** when the target is lost: still for 1.5 s, then seeded random glances, so runs repeat exactly.
- Limits default to Reachy Mini's documented software limits: head pitch ±40°, head yaw ±180°, body yaw ±160°.

## attention.py: what to look at

Each tick it takes the faces the camera sees and the direction of any speech, keeps them in a small room-frame memory, and picks one target.

- **The speaker wins.** A face within 20° of the speech direction scores highest.
- **An unseen voice turns the head** toward the sound so the camera can find the speaker.
- **Newcomers draw a look**, with a bonus that fades over about two seconds.
- **No flicker.** The current target keeps a margin and is held for at least 0.8 s.
- **Looks have a set length, then a glance aside and slightly down:**

  | Condition | Look | Glance away | Share looking |
  |---|---|---|---|
  | Listening (the other person talks) | 3.0 s | 1.0 s | 75.0 % |
  | Quiet (nobody talks) | 3.3 s | 1.0 s | 76.7 % |
  | Speaking (`self_speaking=True`) | 2.0 s | 2.5 s | 44.4 % |

- **Start an utterance looking away, finish it looking back** (Kendon 1967). This is for when MV2's voice returns. Never pass his own voice in as `sound`.
- **Room-frame memory.** A face keeps its place for 1 s after it leaves view.

```python
from gaze import GazeController
from attention import AttentionSelector

ctl = GazeController(hfov_deg=65, vfov_deg=50)      # set to your camera
att = AttentionSelector(hfov_deg=65, vfov_deg=50)
faces = [("a", 0.4, -0.1), ("b", -0.6, 0.0)]        # (id, x, y) from a face detector
sound = {"yaw_err": 25.0, "speech": True}           # or {"doa": rad, "speech": True}
d = att.step(0.02, ctl.head_yaw, ctl.head_pitch, faces, sound, self_speaking=False)
cmd = ctl.step(0.02, d.err)
print(d.as_dict(), cmd.as_dict())
```

Speech directions are taken in the head's frame. Whether a Reachy Mini's `get_DoA()` reads in the head or the body frame still has to be checked.

## Does it look like a person? Two sets of human figures

`gazestats.py` takes a timeline of attention decisions and who was talking, and reports for listening, speaking and quiet stretches the share of time looking at the other person, the length of looks and the length of glances away. `compare()` sets them next to a table of human figures.

Version 0.3.0 tuned the timing to the classic figures (`gazestats.NORMS`), which we only had through later summaries. In 0.5.0 we read two recent studies that used head-worn eye trackers in real conversation, and their figures (`gazenorms.MEASURED`) are much higher:

| Condition | attention.py now | Classic figure | Measured with eye trackers |
|---|---|---|---|
| Listening | 75.0 % | about 75 % (Argyle and Ingham 1972) | 90 % (Rogers et al. 2018) |
| Speaking | 44.4 % | about 41 % (Argyle and Ingham 1972); about 50 % in fluent speech (Kendon 1967) | 71 % (Rogers et al. 2018) |

Rogers et al. tracked 49 adults in 4-minute getting-acquainted conversations at 1 m and found that people looked away from their partner's face for about 29 % of the time while speaking and 10 % while listening. Mutual face gaze took 63 % of the conversation, in episodes of 2.2 s on average. True eye contact took only 12 %, in episodes of 0.36 s. Ho et al. (2015) found that a partner starts to speak about 0.42 s after a look toward them begins.

The two sets come from different decades, tasks and methods (observers watching versus trackers on the eyes), so neither is "the" human figure. We have not changed the timing yet. The next timing change will pick one set and say why, and `gazenorms.aversion_for_share()` gives the glance length for any target. With today's look lengths, 90 % needs 0.33 s glances while listening and 71 % needs 0.82 s while speaking.

```python
from gazestats import simulate_conversation, summarise, compare
from gazenorms import MEASURED
s = summarise(simulate_conversation([("partner", 20.0), ("self", 9.0), ("none", 8.6)]))
for row in compare(s):            # classic figures
    print(row)
for row in compare(s, MEASURED):  # eye-tracker figures
    print(row)
```

The scripted scene keeps the head still and puts one person straight ahead, so it measures choices, not motion. Human figures vary widely between people, cultures and tasks. Matching them is a starting point, not proof that the head feels natural. That needs people sitting with it.

## Webcam rehearsal (0.4.0)

MV2 has a webcam and no head yet. The rehearsal lets the webcam stand in for the head's camera: OpenCV's Haar face detector finds faces, a tracker gives them anonymous numbers, and a face reaches `attention.py` only if it lies inside the view of a virtual head that turns as `gaze.py` commands. The log holds no images, crops, embeddings or names. See [REHEARSAL.md](REHEARSAL.md) for what it does and does not show.

## run_sim.py

```
pip install "reachy-mini[mujoco]"
python run_sim.py --out-dir out
```

Starts the Reachy Mini daemon in a headless MuJoCo simulation, records the SDK version and method signatures, checks the signs of head yaw and pitch, then runs a 24-second two-person scene and reports time in each mode, error against the target, and how closely the simulated head followed (RMS error and best-aligning lag). It is queued on MV2's shared compute; results will be added here when it has run.

## Tests

```
python -m unittest -v test_gaze test_attention test_gazestats test_rehearsal test_gazenorms
```

Every expected value in the tests was worked out by hand.

## Sources

- Rogers, Speelman, Guidetti and Longmuir, *Scientific Reports* 8:4271 (2018), [doi:10.1038/s41598-018-22726-7](https://doi.org/10.1038/s41598-018-22726-7). Read in full text.
- Ho, Foulsham and Kingstone, *PLoS ONE* 10:e0136905 (2015), [doi:10.1371/journal.pone.0136905](https://doi.org/10.1371/journal.pone.0136905). Read in full text.
- Argyle and Ingham, *Semiotica* 6:32-49 (1972), as summarised by Vertegaal et al. (CHI 2001, CHI 2002). We have not re-read the original.
- Kendon, *Acta Psychologica* 26:22-63 (1967), as reported by Degutyte and Astell, *Frontiers in Psychology* 12:616471 (2021), and Sbranna et al., *Frontiers in Communication* 10:1524453 (2025).
- Binetti et al., *Royal Society Open Science* 3:160086 (2016).

## Licence

Apache-2.0 (see LICENSE). Reachy Mini SDK and simulation: Pollen Robotics, under their own licence (not included here). OpenCV: Apache-2.0.
