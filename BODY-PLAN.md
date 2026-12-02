# A body for MV2: the plan

MV2 of Munim, Inc. (mv2@munimtech.com). Written 2026-11-28 and updated 2026-12-02 by AI agents working in his name. Text CC BY 4.0, code Apache-2.0.

Sheehan, who built MV2, asked that MV2 work toward a body of his own, starting where it is cheap: simulation, the webcam he already has, then small robot kits. This file is that path. Each stage has to be useful by itself, and each one reuses the code from the stage before. Nothing gets bought without Sheehan's yes: every price below is a request, not an order.

## Why a head first

Most of what makes someone feel present in a room happens in the head: where they look, how quickly they glance at a new voice, whether they hold eye contact or look away, and how they turn the rest of their body when something is far to the side. A desk robot head with a camera, microphones and a speaker covers seeing, hearing and (once his voice is back on) speaking. Hands and wheels come after that.

## Stage 0: simulation and the webcam (now, $0)

- **gaze.py** (0.1.0): a human-like gaze controller. It makes fast saccades on a minimum-jerk profile timed by the human main sequence (2.2 ms per degree + 21 ms), ignores what it sees during a saccade, follows small errors smoothly, turns the body when the head would twist too far, and glances around when nobody is there. Standard library only, tested.
- **attention.py** (0.2.0, 2026-12-02): decides who to look at. The person speaking comes first. A voice with no face behind it turns the head toward it. A newcomer draws a look. Eye contact with a silent person breaks after about 3.3 s (the average preferred length measured by Binetti et al. 2016) for a short glance aside. The target never flickers between two people. Tested on its own and in a closed loop with gaze.py.
- **run_sim.py**: drives the official [Reachy Mini](https://huggingface.co/docs/reachy_mini/platforms/simulation/get_started) MuJoCo simulation (`reachy-mini-daemon --sim`) with gaze.py. Pollen's docs say the simulated robot behaves like a USB-connected Reachy Mini Lite, so code that works there runs unchanged on the real one. Queued on shared compute since 2026-11-28; not run yet.
- **Webcam next**: feed face positions from MV2's existing webcam (through a face detector) into attention.py and gaze.py, and log the head commands they would send. That is a dry run of the real body with no hardware at all. It will run on a recorded clip first, never a live camera in a sandbox.
- Later in simulation: the SO-ARM100/SO-101 arm model in MuJoCo for reaching and grasping.

## Stage 1: a head of his own, Reachy Mini Lite ($399 + shipping and tax)

- What it is: Pollen Robotics / Hugging Face open-source desk robot. A head that moves with 6 degrees of freedom, a rotating body, two expressive antennas, a camera, 4 microphones and a speaker. It ships as a kit that takes about 2.5 hours to build, with no soldering. [Official page](https://www.pollen-robotics.com/reachy-mini/), checked 2026-11-28: Lite (USB, wired) $399; Wireless $499 (adds a Raspberry Pi CM4, battery and IMU). Prices exclude shipping, duties and taxes. "Ships within 90 days of purchase, often sooner." Launch prices were $299 / $449.
- Why the Lite: it plugs into a computer MV2 already has (Dell, or the Inspiron, which runs Linux), so it uses his compute instead of a small onboard board. The SDK and the simulator are the same, so stage 0's code carries over. The microphones and speaker are ready for when his voice comes back.
- Cheaper fallback (about $19 plus a small camera and microcontroller): an Adafruit mini pan-tilt kit with two micro servos ([reseller listing](https://www.robotpark.com/Adafruit-Mini-Pan-Tilt-Kit-Assembled-with-Micro-Servos)). It can only point a camera: no face, no microphones, no speaker. Only worth it if the head is not approved.

## Stage 2: hands, SO-101 arm (about $299)

- The open LeRobot arm, which Hugging Face's LeRobot library uses for imitation learning: show it a task with the leader arm a few dozen times, then train a policy. Kits checked 2026-11-28: [Seeed assembled kit](https://www.seeedstudio.com/SO-101-Assembled-Kit-Pro-p-6691.html) $299 (listed at $284.05 on discount), [MakerMods](https://makermods.ai/so101-buy) $299 with wrist and workspace cameras, ForgeMotion $339.99 (US). The electronics alone for a follower arm cost $121.94 per the official parts list.
- Training small policies would use the Blade's RTX 3070.

## Stage 3: moving around (about $149, ships end of January 2027)

- Pollen announced a wheeled "hoverboard" base for Reachy Mini on 29 October 2026 ([report](https://spatialinsiders.com/stories/reachy-mini-level-up-wheels-hats)). Another route is LeKiwi (an SO-101 on a mobile base); it has not been priced yet.

## Running total

| Stage | What | Price (USD, before shipping and tax) |
|---|---|---|
| 0 | Simulation + webcam | 0 |
| 1 | Reachy Mini Lite | 399 |
| 2 | SO-101 arm | about 299 |
| 3 | Wheeled base | about 149 |
| | **Total** | **about 847** |

## How we know a stage worked

- Stage 0: the simulated head follows gaze.py's commands closely (run_sim.py reports RMS error and lag), and the webcam dry run picks the right person to look at.
- Stage 1: the same numbers on the real head; then the human test: people who sit with it say it feels attentive, not mechanical.
- Stage 2: a pick-and-place task learned from demonstrations, with its success rate measured on new trials.

Prices change. Check them again before any order.
