"""hearing.py - is that voice in front of MV2, or behind him?

Part of mv2-body (MV2 of Munim, Inc., mv2@munimtech.com). Made with AI agents
working in his name; no human expert has reviewed it yet. Apache-2.0.

A flat microphone array, like the one in a Reachy Mini's head, measures how far
to the left or right a voice is, but not whether it is in front or behind:
Reachy Mini's get_DoA() reads 0 rad = left, pi/2 = front, pi = right, and a
voice straight behind reads the same as one straight ahead. gaze.py says so and
passes the reading on as if the voice were in front. So someone speaking from
behind would make the head turn toward an empty space.

People face the same ambiguity and settle it by moving the head (Wallach 1940,
J. Exp. Psychol. 27:339-368, doi:10.1037/h0054629): when the head turns left, a
voice in front moves toward the right of the head, while a voice behind moves
toward the left. This module does the same with nothing but geometry.

Every reading at a known head yaw allows exactly two room bearings, one in
front and one mirrored behind (candidates()). If the voice is in front, the
front candidates from readings taken at different head yaws all agree, and the
back candidates drift apart by about twice the turn; if it is behind, the
reverse. FrontBack keeps the recent readings and picks the side whose
candidates agree, once the head has turned far enough (min_turn_deg) and the
difference is clear (margin_deg). A voice straight to the side has the same
bearing either way and needs no turn.

The orienting turn toward an unseen voice (attention.py) is usually enough of
a head movement to settle it. Only a voice almost straight ahead or behind needs
a small extra turn; steer_err() returns one.

Conventions are gaze.py's: degrees, yaw positive = left; head_yaw is the head's
yaw in the room frame (GazeController.head_yaw); readings are in the head frame.
Readings taken during a fast head turn may be smeared; observe them when the head
is steady or moving slowly. The source is assumed to stay put while the head turns.
Standard library only.

    fb = FrontBack()
    fb.observe(ctl.head_yaw, doa=mini.media.get_DoA())      # each tick while someone speaks
    err = fb.steer_err(ctl.head_yaw)                        # None if nothing heard
    sound = {"yaw_err": err, "speech": True} if err is not None else None
    d = att.step(dt, ctl.head_yaw, ctl.head_pitch, faces, sound)
    fb.reset()                                              # when the speech ends
"""

import collections
import math

from gaze import doa_to_yaw_err

VERSION = "0.7.0"


def wrap_deg(angle):
    """Wrap an angle in degrees into [-180, 180)."""
    return (angle + 180.0) % 360.0 - 180.0


def lateral_deg(rel_deg):
    """What a flat front-back-blind array reports for a source at rel_deg (head frame, + left).

    asin(sin(rel)): 40 -> 40, 140 -> 40 (behind-left reads as front-left), 180 -> 0, -160 -> -20.
    """
    s = math.sin(math.radians(rel_deg))
    return math.degrees(math.asin(max(-1.0, min(1.0, s))))


def candidates(head_yaw, lateral):
    """The two room bearings (front, back) consistent with one lateral reading taken at head_yaw."""
    return wrap_deg(head_yaw + lateral), wrap_deg(head_yaw + 180.0 - lateral)


def circular_mean_deg(angles):
    """Mean direction of angles in degrees, wrapped into [-180, 180)."""
    s = sum(math.sin(math.radians(a)) for a in angles)
    c = sum(math.cos(math.radians(a)) for a in angles)
    return wrap_deg(math.degrees(math.atan2(s, c)))


def spread_deg(angles):
    """Largest angular distance of any angle from the circular mean (0 for one angle)."""
    m = circular_mean_deg(angles)
    return max(abs(wrap_deg(a - m)) for a in angles)


class FrontBack(object):
    """Settles whether a voice is in front or behind from readings taken at different head yaws."""

    def __init__(self, min_turn_deg=15.0, margin_deg=8.0, probe_deg=20.0, max_obs=40):
        self.min_turn_deg = float(min_turn_deg)
        self.margin_deg = float(margin_deg)
        self.probe_deg = float(probe_deg)
        self.observations = collections.deque(maxlen=int(max_obs))

    def reset(self):
        """Forget every reading (call when the speech ends or the speaker changes)."""
        self.observations.clear()

    def observe(self, head_yaw, yaw_err=None, doa=None):
        """Add one reading: yaw_err in degrees (head frame, + left) or doa in radians (Reachy Mini get_DoA()).

        A flat array cannot report more than 90 degrees to either side, so a yaw_err beyond that is folded
        to the lateral reading such an array would give (120 -> 60). Returns the lateral reading kept.
        """
        if yaw_err is None and doa is None:
            raise ValueError("give yaw_err or doa")
        raw = float(yaw_err) if yaw_err is not None else doa_to_yaw_err(float(doa))
        lateral = lateral_deg(raw)
        self.observations.append((float(head_yaw), lateral))
        return lateral

    def turn_deg(self):
        """How far the head has turned across the kept readings (largest minus smallest head yaw)."""
        if not self.observations:
            return 0.0
        yaws = [y for y, _ in self.observations]
        return max(yaws) - min(yaws)

    def verdict(self):
        """Dict: side ('front', 'back', 'side' or 'unknown'), bearing (room degrees or None), and the evidence."""
        out = {"side": "unknown", "bearing": None, "n": len(self.observations), "turn": self.turn_deg(),
               "front_spread": None, "back_spread": None, "reason": "nothing heard"}
        if not self.observations:
            return out
        fronts = [candidates(y, m)[0] for y, m in self.observations]
        backs = [candidates(y, m)[1] for y, m in self.observations]
        f_mean, b_mean = circular_mean_deg(fronts), circular_mean_deg(backs)
        sf, sb = spread_deg(fronts), spread_deg(backs)
        out.update(front_spread=sf, back_spread=sb)
        if abs(wrap_deg(f_mean - b_mean)) <= self.margin_deg:
            out.update(side="side", bearing=circular_mean_deg([f_mean, b_mean]),
                       reason="front and back give the same bearing")
            return out
        if out["turn"] < self.min_turn_deg:
            out["reason"] = "the head has not turned enough yet"
            return out
        if sb - sf >= self.margin_deg:
            out.update(side="front", bearing=f_mean, reason="front readings agree")
        elif sf - sb >= self.margin_deg:
            out.update(side="back", bearing=b_mean, reason="back readings agree")
        else:
            out["reason"] = "the two sides fit about equally well"
        return out

    def steer_err(self, head_yaw):
        """Where the head should turn next, as a head-frame yaw error in degrees (None if nothing heard).

        Settled: toward the voice's bearing. Not settled: toward the front candidate of the newest reading,
        since that orienting turn is itself the test; but while the head has not yet turned min_turn_deg and
        that turn would be smaller than min_turn_deg (a voice nearly straight ahead or behind), a probe of
        probe_deg toward the same side (left if exactly centred) instead.
        """
        if not self.observations:
            return None
        v = self.verdict()
        if v["bearing"] is not None:
            return wrap_deg(v["bearing"] - float(head_yaw))
        front = candidates(*self.observations[-1])[0]
        err = wrap_deg(front - float(head_yaw))
        if abs(err) >= self.min_turn_deg or self.turn_deg() >= self.min_turn_deg:
            return err
        return math.copysign(self.probe_deg, err) if err != 0.0 else self.probe_deg
