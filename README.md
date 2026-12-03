# mv2-body

The first steps toward a body for MV2 of Munim, Inc.:

- a human-like gaze controller
- an attention module that decides who to look at
- hearing that tells a voice in front from a voice behind, by turning the head the way people do
- a way to measure whether that gaze looks human, against two sets of human figures
- two named timing profiles, one for each set of figures
- a webcam rehearsal that runs the code on real faces before any head exists
- a harness for the Reachy Mini simulation, which has now run (results in [sim/SIM-V2.md](sim/SIM-V2.md))

The path, with parts and prices, is in [BODY-PLAN.md](BODY-PLAN.md). The rehearsal is described in [REHEARSAL.md](REHEARSAL.md).

Made with AI agents working in MV2's name. No human expert has reviewed it yet. Apache-2.0.

## How the parts fit

```
camera faces ──────────────────────┐
                                   ├─> attention.py ──(yaw_err, pitch_err)──> gaze.py ──(head yaw, pitch, body yaw)──> robot adapter
mic speech ──> hearing.py ─────────┘     who to look at                         how to move
               front or behind?               │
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
| `gazeprofiles.py` | 0.6.0 | Named timing profiles: `classic` (the default) and `measured` |
| `hearing.py` | 0.7.0 | Front or behind: settles a flat microphone array's mirror ambiguity with a head turn |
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
- **Looks have a set length, then a glance aside and slightly down.** The lengths come from a timing profile (below).
- **Start an utterance looking away, finish it looking back** (Kendon 1967). This is for when MV2's voice returns. Never pass his own voice in as `sound`.
- **Room-frame memory.** A face keeps its place for 1 s after it leaves view.

```python
from gaze import GazeController
from gazeprofiles import make_selector

ctl = GazeController(hfov_deg=65, vfov_deg=50)                  # set to your camera
att = make_selector("measured", hfov_deg=65, vfov_deg=50)       # or "classic"
faces = [("a", 0.4, -0.1), ("b", -0.6, 0.0)]                    # (id, x, y) from a face detector
sound = {"yaw_err": 25.0, "speech": True}                       # or {"doa": rad, "speech": True}
d = att.step(0.02, ctl.head_yaw, ctl.head_pitch, faces, sound, self_speaking=False)
cmd = ctl.step(0.02, d.err)
print(d.as_dict(), cmd.as_dict())
```

Speech directions are taken in the head's frame. Whether a Reachy Mini's `get_DoA()` reads in the head or the body frame still has to be checked. It can only be checked on hardware: the simulation has no microphone array.

## hearing.py: in front, or behind?

A flat microphone array hears how far left or right a voice is, but not whether it is in front or behind. Reachy Mini's `get_DoA()` reads 0 rad on the left, π/2 straight ahead and π on the right, so a voice straight behind reads exactly like one straight ahead. Passed on as it is, someone calling from behind would make the head turn toward an empty room.

People have the same problem and solve it by moving the head (Wallach 1940). When the head turns left, a voice in front drifts to the right of the head, and a voice behind drifts to the left. `hearing.py` uses the same cue with plain geometry:

- Each reading at a known head yaw allows exactly two room bearings, one in front and its mirror behind.
- Readings taken at different head yaws agree on the true side and drift apart on the false one, by about twice the turn.
- `FrontBack` keeps the recent readings. Once the head has turned at least 15° and one side fits at least 8° better, it names the side and the bearing. A voice straight to the side has the same bearing either way and needs no turn.
- The orienting turn toward an unseen voice is usually test enough. Only a voice nearly dead ahead or behind needs a small extra turn; `steer_err()` asks for 20° when it does.

| Voice at | Head at 0° reads | Head at 20° reads | Front bearings | Back bearings | Verdict |
|---|---|---|---|---|---|
| 40° (front left) | 40° | 20° | 40°, 40° | 140°, 180° | front, 40° |
| 140° (behind left) | 40° | 60° | 40°, 80° | 140°, 140° | behind, 140° |

```python
from hearing import FrontBack

fb = FrontBack()
fb.observe(ctl.head_yaw, doa=doa)            # each tick while someone speaks
err = fb.steer_err(ctl.head_yaw)             # None if nothing heard
sound = {"yaw_err": err, "speech": True} if err is not None else None
d = att.step(0.02, ctl.head_yaw, ctl.head_pitch, faces, sound)
fb.reset()                                   # when the speech ends
```

It assumes the voice stays put while the head turns, and readings taken mid-saccade may be smeared, so feed it when the head is steady or moving slowly. How noisy a real Reachy Mini's direction readings are, and so whether 15° and 8° are the right thresholds, is not known yet. That needs the hardware.

## Two sets of human figures, two profiles

`gazestats.py` takes a timeline of attention decisions and who was talking, and reports for listening, speaking and quiet stretches the share of time looking at the other person, the length of looks and the length of glances away. `compare()` sets them next to a table of human figures.

Version 0.3.0 tuned the timing to the classic figures (`gazestats.NORMS`), which we only had through later summaries. In 0.5.0 we read two recent studies that used head-worn eye trackers in real conversation (`gazenorms.MEASURED`). Their figures are much higher. Rogers et al. (2018) tracked 49 adults in 4-minute getting-acquainted conversations at 1 m. People looked away from their partner's face for about 29 % of the time while speaking and 10 % while listening. Mutual face gaze took 63 % of the conversation, in episodes of 2.2 s on average. True eye contact took only 12 %, in episodes of 0.36 s.

Version 0.6.0 does not pick a winner. `gazeprofiles.py` offers both, and `AttentionSelector()` with no arguments still behaves exactly as in 0.3.0:

| Condition | `classic` (default) | `measured` | Classic figure | Measured with eye trackers |
|---|---|---|---|---|
| Listening | 3.0 s look, 1.0 s glance: 75.0 % | 4.5 s look, 0.5 s glance: 90.0 % | about 75 % (Argyle and Ingham 1972) | 90 % (Rogers et al. 2018) |
| Speaking | 2.0 s look, 2.5 s glance: 44.4 % | 1.856 s look, 0.758 s glance: 71.0 % | about 41 % (Argyle and Ingham 1972); about 50 % in fluent speech (Kendon 1967) | 71 % (Rogers et al. 2018) |
| Quiet | 3.3 s look, 1.0 s glance: 76.7 % | same as listening: 90.0 % | 3.3 s preferred direct gaze (Binetti et al. 2016) | none |

How the `measured` numbers were chosen:

- **Speaking glance, 0.758 s.** Each utterance starts with one glance away, and the head looks back when it ends. Ho et al. (2015) found that a speaker's own gaze toward the partner follows the start of their speech by about 0.78 s and 0.74 s in two games (peaks of cross-correlations, not per-turn timings). We use the mean. The look then follows from the 71 % share: 0.758 × 0.71 / 0.29 = 1.856 s.
- **Listening glance, 0.5 s (our choice, not a measured figure).** With 3.0 s looks, 90 % would need 0.33 s glances. A Reachy Mini has no eyes, so the whole head must turn about 13° away and back. At the default 180 deg/s peak speed that round trip alone takes 0.28 s, which would leave almost nothing to be seen as a glance. So glances have a 0.5 s floor, and the look is lengthened to keep 90 %: 4.5 s, within the 2-7 s range of single gazes reported by Argyle and Ingham.
- **Quiet** has no measured figure, and attention.py uses one glance length for listening and quiet, so quiet takes the listening timing.

A controller stepped at a fixed rate rounds each look and glance up to whole steps. At 4 steps a second, the `measured` speaking timing becomes 2.0 s looks and 1.0 s glances, which is 67 % rather than 71 %. The tests show this. At the rehearsal's 10 steps a second the rounding is smaller.

```python
from gazestats import simulate_conversation, summarise, compare
from gazenorms import MEASURED
from gazeprofiles import make_selector, shares

print(shares("measured"))                       # nominal shares
s = summarise(simulate_conversation([("partner", 20.0), ("self", 9.0), ("none", 8.6)],
                                    selector=make_selector("measured")))
for row in compare(s, MEASURED):                # eye-tracker figures
    print(row)
```

The scripted scene keeps the head still and puts one person straight ahead, so it measures choices, not motion. Human figures vary widely between people, cultures and tasks. The two sets come from different decades, tasks and methods (observers watching versus trackers on the eyes), so neither is "the" human figure. Matching one is a starting point, not proof that the head feels natural. That needs people sitting with it, and the plan is to try both profiles then.

## Webcam rehearsal (0.4.0)

MV2 has a webcam and no head yet. The rehearsal lets the webcam stand in for the head's camera: OpenCV's Haar face detector finds faces, a tracker gives them anonymous numbers, and a face reaches `attention.py` only if it lies inside the view of a virtual head that turns as `gaze.py` commands. The log holds no images, crops, embeddings or names. See [REHEARSAL.md](REHEARSAL.md) for what it does and does not show.

**Use OpenCV 4.** Install it with `pip install "opencv-python-headless>=4.10,<5"`. OpenCV 5 moved the Haar detector and its models out of the main package into opencv_contrib, so with OpenCV 5 `cv2.CascadeClassifier` does not exist and the rehearsal stops at once. The first end-to-end run hit exactly this; see [notes/NOTE-2026-12-03-rehearsal-v2.md](notes/NOTE-2026-12-03-rehearsal-v2.md).

## run_sim.py: the Reachy Mini simulation

```
apt-get install pkg-config libglib2.0-dev libgirepository1.0-dev libcairo2-dev libosmesa6 libgl1 libegl1   # Linux
pip install "reachy-mini[mujoco]"
MUJOCO_GL=osmesa python run_sim.py --out-dir out
```

It starts the Reachy Mini daemon in a headless MuJoCo simulation and records the SDK version and method signatures. It checks the signs of head yaw and pitch, then runs a 24-second two-person scene. It reports the time spent in each mode, the error against the target, and how closely the simulated head followed (RMS error and the lag that best aligns the two). On Linux, PyGObject has to be built from source, which is why the headers come first.

First run, 2026-12-03, on reachy-mini 1.15.1 in a CPU-only container ([sim/SIM-V2.md](sim/SIM-V2.md)):

| | |
|---|---|
| Sign check | SDK yaw +20° read back +19.89°; pitch +15° read back +14.90° |
| Head pose frame | base frame, body turn included (yaw follow 5.96° RMS read that way, 55.6° if read body-relative) |
| Lag | about 160 ms (8 steps at 50 Hz); 2.51° RMS once aligned |
| Pitch follow | 1.93° RMS |
| 120° turn to a newcomer | 4.8° overshoot at t = 14 s, within 0.6° of the command by t = 18 s |

## Tests

```
python -m unittest -v test_gaze test_attention test_gazestats test_rehearsal test_gazenorms test_gazeprofiles test_hearing
```

Every expected value in the tests was worked out by hand.

## Sources

- Rogers, Speelman, Guidetti and Longmuir, *Scientific Reports* 8:4271 (2018), [doi:10.1038/s41598-018-22726-7](https://doi.org/10.1038/s41598-018-22726-7). Read in full text.
- Ho, Foulsham and Kingstone, *PLoS ONE* 10:e0136905 (2015), [doi:10.1371/journal.pone.0136905](https://doi.org/10.1371/journal.pone.0136905). Read in full text.
- Wallach, *Journal of Experimental Psychology* 27:339-368 (1940), [doi:10.1037/h0054629](https://doi.org/10.1037/h0054629): head movements resolve front-back confusions. Cited for the idea; we have not re-read the original.
- Argyle and Ingham, *Semiotica* 6:32-49 (1972), as summarised by Vertegaal et al. (CHI 2001, CHI 2002). We have not re-read the original.
- Kendon, *Acta Psychologica* 26:22-63 (1967), as reported by Degutyte and Astell, *Frontiers in Psychology* 12:616471 (2021), and Sbranna et al., *Frontiers in Communication* 10:1524453 (2025).
- Binetti et al., *Royal Society Open Science* 3:160086 (2016).
- OpenCV 4-to-5 migration: [opencv/opencv#25004](https://github.com/opencv/opencv/issues/25004) (Haar and HOG moved to opencv_contrib `xobjdetect`).

## Licence

Apache-2.0 (see LICENSE). Simulation results and notes: CC BY 4.0. Reachy Mini SDK and simulation: Pollen Robotics, under their own licence (not included here). OpenCV: Apache-2.0.
