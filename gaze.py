"""gaze.py - human-like gaze control for a small robot head.

Part of mv2-body, step 0 of MV2's path to a body of his own (MV2 of Munim, Inc.,
mv2@munimtech.com). Made with AI agents working in his name. Apache-2.0.

Standard library only. The controller does not talk to any robot: it turns
"where is the thing I want to look at" into head yaw, head pitch and body yaw
targets, and an adapter (run_sim.py for the Reachy Mini MuJoCo simulation)
sends them. The same numbers can drive a real head later.

Conventions used in this module (degrees throughout):
  yaw   positive = turn LEFT (counter-clockwise seen from above)
  pitch positive = look UP
  image coordinates x, y in [-1, 1]: x positive = right of centre,
  y positive = below centre (the usual image convention)
An adapter converts to its robot's own signs; run_sim.py measures them.

What makes it human-like, and where each rule comes from:
  * Large errors are closed with a saccade: one fast jump on a minimum-jerk
    profile whose duration follows the human saccade main sequence,
    D = 2.2 ms/deg * A + 21 ms (Carpenter, Movements of the Eyes, 1988),
    lengthened when the robot's speed limit needs more time.
  * During a saccade new observations are ignored (people barely see during
    their own saccades, "saccadic suppression"; for a camera head it also
    avoids acting on motion-blurred frames).
  * Small errors are closed by smooth pursuit: proportional, speed-capped.
  * When the head turns far, the body turns too, so the head never sits at
    its twist limit (people turn their torso the same way).
  * With nothing to look at, the head holds briefly, then glances around at
    random intervals instead of freezing.

Safety limits default to the Reachy Mini's documented software limits
(Pollen Robotics, Core Concepts, checked 2026-11-28): head pitch and roll
+-40 deg, head yaw +-180 deg, body yaw +-160 deg, at most 65 deg between
head yaw and body yaw.
"""

import math
import random

VERSION = "0.1.0"

REACHY_MINI_LIMITS = {
    "pitch": 40.0,
    "yaw": 180.0,
    "body_yaw": 160.0,
    "yaw_delta": 65.0,
}


def clamp(value, low, high):
    """Clamp value into [low, high]."""
    return max(low, min(high, value))


def image_to_angles(x, y, hfov_deg, vfov_deg):
    """Normalised image position -> (yaw_err, pitch_err) in degrees.

    Pinhole camera: a point at the image edge (x = 1) is half the field of
    view away from the optical axis. A target right of centre needs a turn to
    the right (negative yaw); a target below centre needs a look down
    (negative pitch).
    """
    if not (0.0 < hfov_deg < 180.0 and 0.0 < vfov_deg < 180.0):
        raise ValueError("field of view must be between 0 and 180 degrees")
    yaw = -math.degrees(math.atan(x * math.tan(math.radians(hfov_deg) / 2.0)))
    pitch = -math.degrees(math.atan(y * math.tan(math.radians(vfov_deg) / 2.0)))
    return yaw, pitch


def doa_to_yaw_err(doa_rad):
    """Sound direction of arrival -> yaw error in degrees.

    Uses the Reachy Mini convention for get_DoA(): 0 rad = left,
    pi/2 = front (or back: a flat microphone array cannot tell them apart),
    pi = right. Result: +90 for a sound on the left, -90 on the right.
    """
    return 90.0 - math.degrees(doa_rad)


def minimum_jerk(tau):
    """Minimum-jerk position profile s(tau) for tau in [0, 1]."""
    tau = clamp(tau, 0.0, 1.0)
    return tau ** 3 * (10.0 - 15.0 * tau + 6.0 * tau * tau)


def saccade_duration_s(amplitude_deg, max_speed_dps=None):
    """Duration of a saccade of the given amplitude, in seconds.

    Human main sequence D = 2.2 ms/deg * A + 21 ms. A minimum-jerk move of
    amplitude A over T seconds peaks at 1.875 * A / T, so a robot limited to
    max_speed_dps needs at least T = 1.875 * A / max_speed_dps.
    """
    amplitude = abs(amplitude_deg)
    duration = (2.2 * amplitude + 21.0) / 1000.0
    if max_speed_dps:
        duration = max(duration, 1.875 * amplitude / max_speed_dps)
    return duration


class GazeCommand(object):
    """One control step's output."""

    __slots__ = ("head_yaw", "head_pitch", "body_yaw", "mode")

    def __init__(self, head_yaw, head_pitch, body_yaw, mode):
        self.head_yaw = head_yaw
        self.head_pitch = head_pitch
        self.body_yaw = body_yaw
        self.mode = mode

    def as_dict(self):
        return {
            "head_yaw": self.head_yaw,
            "head_pitch": self.head_pitch,
            "body_yaw": self.body_yaw,
            "mode": self.mode,
        }


class GazeController(object):
    """Saccade / pursuit / hold / idle gaze controller with body follow.

    Call step(dt, err) at a fixed rate. err is (yaw_err, pitch_err) of the
    target relative to where the head points now, or None when nothing is
    seen. Modes: "saccade", "pursuit", "hold", "idle", "idle-saccade".
    """

    def __init__(self, hfov_deg=65.0, vfov_deg=50.0, saccade_threshold_deg=5.0,
                 max_speed_dps=180.0, pursuit_gain=4.0, pursuit_max_dps=60.0,
                 body_follow_deg=40.0, body_speed_dps=45.0, lost_timeout_s=1.5,
                 idle_amplitude_deg=15.0, idle_mean_interval_s=2.5,
                 idle_min_interval_s=0.4, limits=None, seed=0):
        self.hfov_deg = hfov_deg
        self.vfov_deg = vfov_deg
        self.saccade_threshold_deg = saccade_threshold_deg
        self.max_speed_dps = max_speed_dps
        self.pursuit_gain = pursuit_gain
        self.pursuit_max_dps = pursuit_max_dps
        self.body_follow_deg = body_follow_deg
        self.body_speed_dps = body_speed_dps
        self.lost_timeout_s = lost_timeout_s
        self.idle_amplitude_deg = idle_amplitude_deg
        self.idle_mean_interval_s = idle_mean_interval_s
        self.idle_min_interval_s = idle_min_interval_s
        self.limits = dict(REACHY_MINI_LIMITS)
        if limits:
            self.limits.update(limits)
        if self.body_follow_deg > self.limits["yaw_delta"]:
            raise ValueError("body_follow_deg must not exceed the yaw_delta limit")
        self._rng = random.Random(seed)
        self.head_yaw = 0.0
        self.head_pitch = 0.0
        self.body_yaw = 0.0
        self.mode = "idle"
        self._saccade = None  # [y0, p0, y1, p1, duration, elapsed, mode]
        self._since_seen = float("inf")
        self._idle_clock = 0.0
        self._next_idle = self._draw_idle_interval()

    # ----- public -------------------------------------------------------
    def observe_image(self, x, y):
        """Image position (x, y in [-1, 1]) -> err tuple for step()."""
        return image_to_angles(x, y, self.hfov_deg, self.vfov_deg)

    def step(self, dt, err=None):
        if not dt > 0:
            raise ValueError("dt must be positive")
        if self._saccade is not None:
            # Saccadic suppression: observations are ignored mid-saccade.
            if err is not None:
                self._since_seen = 0.0
            self._advance_saccade(dt)
        elif err is not None:
            self._since_seen = 0.0
            yaw_err, pitch_err = float(err[0]), float(err[1])
            if math.hypot(yaw_err, pitch_err) > self.saccade_threshold_deg:
                self._start_saccade(self.head_yaw + yaw_err,
                                    self.head_pitch + pitch_err, "saccade")
                self._advance_saccade(dt)
            else:
                self.mode = "pursuit"
                self.head_yaw += self._pursuit_delta(yaw_err, dt)
                self.head_pitch += self._pursuit_delta(pitch_err, dt)
        else:
            self._since_seen += dt
            if self._since_seen < self.lost_timeout_s:
                self.mode = "hold"
            else:
                self.mode = "idle"
                self._idle_clock += dt
                if self._idle_clock >= self._next_idle:
                    self._idle_clock = 0.0
                    self._next_idle = self._draw_idle_interval()
                    amp = self.idle_amplitude_deg
                    goal_yaw = self.body_yaw + self._rng.uniform(-amp, amp)
                    goal_pitch = self._rng.uniform(-amp / 2.0, amp / 2.0)
                    self._start_saccade(goal_yaw, goal_pitch, "idle-saccade")
        self._apply_body_and_limits(dt)
        return self.command()

    def command(self):
        return GazeCommand(self.head_yaw, self.head_pitch, self.body_yaw, self.mode)

    # ----- internals ----------------------------------------------------
    def _draw_idle_interval(self):
        return max(self.idle_min_interval_s,
                   self._rng.expovariate(1.0 / self.idle_mean_interval_s))

    def _pursuit_delta(self, err, dt):
        step = clamp(self.pursuit_gain * err * dt,
                     -self.pursuit_max_dps * dt, self.pursuit_max_dps * dt)
        if abs(step) > abs(err):
            step = err
        return step

    def _start_saccade(self, goal_yaw, goal_pitch, mode):
        lim = self.limits
        goal_yaw = clamp(goal_yaw, -lim["yaw"], lim["yaw"])
        goal_pitch = clamp(goal_pitch, -lim["pitch"], lim["pitch"])
        amplitude = math.hypot(goal_yaw - self.head_yaw, goal_pitch - self.head_pitch)
        duration = saccade_duration_s(amplitude, self.max_speed_dps)
        self._saccade = [self.head_yaw, self.head_pitch, goal_yaw, goal_pitch,
                         duration, 0.0, mode]
        self.mode = mode

    def _advance_saccade(self, dt):
        s = self._saccade
        s[5] += dt
        tau = s[5] / s[4] if s[4] > 0 else 1.0
        p = minimum_jerk(tau)
        self.head_yaw = s[0] + (s[2] - s[0]) * p
        self.head_pitch = s[1] + (s[3] - s[1]) * p
        self.mode = s[6]
        if tau >= 1.0:
            self._saccade = None

    def _apply_body_and_limits(self, dt):
        lim = self.limits
        # Where the head is heading: the saccade goal if one is under way.
        aim = self._saccade[2] if self._saccade is not None else self.head_yaw
        delta = aim - self.body_yaw
        if abs(delta) > self.body_follow_deg:
            wanted = aim - math.copysign(self.body_follow_deg, delta)
            move = clamp(wanted - self.body_yaw,
                         -self.body_speed_dps * dt, self.body_speed_dps * dt)
            self.body_yaw += move
        self.body_yaw = clamp(self.body_yaw, -lim["body_yaw"], lim["body_yaw"])
        self.head_pitch = clamp(self.head_pitch, -lim["pitch"], lim["pitch"])
        low = max(-lim["yaw"], self.body_yaw - lim["yaw_delta"])
        high = min(lim["yaw"], self.body_yaw + lim["yaw_delta"])
        self.head_yaw = clamp(self.head_yaw, low, high)
