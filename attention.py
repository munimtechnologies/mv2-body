"""attention.py - who to look at, and when to look away.

Part of mv2-body (MV2 of Munim, Inc., mv2@munimtech.com). Made with AI agents
working in his name; no human expert has reviewed it yet. Apache-2.0.

gaze.py decides HOW the head moves (saccade, pursuit, body follow). This module
decides WHAT it looks at. Each tick it takes the faces the camera sees and the
direction of any speech the microphones hear, keeps them in a small world-frame
memory, and returns one target as an error (yaw_err, pitch_err) that
GazeController.step() takes directly. Standard library only.

Conventions are gaze.py's: degrees, yaw positive = left, pitch positive = up,
image x, y in [-1, 1] with x right and y down. head_yaw / head_pitch are the
head's current angles in the room frame (GazeController.head_yaw / head_pitch),
so a face seen once keeps its place in the room after the head turns away.

The rules, and where they come from:
  * Listeners look at whoever is talking. A face whose direction matches the
    speech direction scores highest.
  * A voice with no face behind it pulls the head round (the orienting
    response): the head turns toward the sound so the camera can find the
    speaker. Once a face shows up within speaker_match_deg of the voice, that
    face takes over.
  * Newcomers draw a look: a face seen for the first time gets a bonus that
    fades within a couple of seconds.
  * No flicker: the current target keeps a stickiness margin and is held for
    at least min_dwell_s before another one may take over.
  * Looks have a human length and a human share of the time (0.3.0). A look
    at the target lasts a set time, then the head glances aside and slightly
    down, then comes back. The look and glance lengths depend on who is
    talking, and are set so that the share of time spent looking matches
    published conversation figures (gazestats.py measures it):
      - listening (the face is speaking): 3.0 s look, 1.0 s away = 75 %.
        Argyle and Ingham 1972 (Semiotica 6:32-49) report about 75 % gaze
        while listening and single gazes of about 3 s on average (2-7 s), as
        summarised by Vertegaal et al. (CHI 2001; CHI 2002).
      - quiet (nobody speaking): 3.3 s look, 1.0 s away = 76.7 %. 3.3 s is the
        average preferred length of eye contact in Binetti et al. 2016 (Royal
        Society Open Science 3:160086).
      - speaking (self_speaking=True, for when MV2's voice is back): 2.0 s
        look, 2.5 s away = 44.4 %, between Argyle and Ingham's about 41 % and
        Kendon's about 50 % during fluent speech (Kendon 1967, Acta
        Psychologica 26:22-63, as reported by Degutyte and Astell 2021,
        Frontiers in Psychology 12:616471).
  * Speakers look away as they start and look back as they finish. Kendon
    (1967) found that over 70 % of utterances began with the speaker looking
    away and over 70 % ended with the speaker looking at the listener (as
    reported by Sbranna et al. 2025, Frontiers in Communication 10:1524453).
    So when self_speaking turns on, the head glances away at once; when it
    turns off, any glance ends and the head looks back at the listener.
Speech directions are assumed to be measured in the head frame (sound yaw_err
relative to where the head points). On a Reachy Mini this still has to be
checked against the hardware or the simulation. While MV2 is speaking, his own
voice must not be passed in as sound (it would come from his own speaker).
"""

import math
import random

from gaze import doa_to_yaw_err, image_to_angles

VERSION = "0.3.0"


def wrap_deg(angle):
    """Wrap an angle in degrees into [-180, 180)."""
    return (angle + 180.0) % 360.0 - 180.0


class Decision(object):
    """What to look at this tick.

    kind is "face", "avert", "voice" or "none"; face_id names the face for
    "face" and "avert"; err is (yaw_err, pitch_err) in degrees for
    GazeController.step(), or None when there is nothing to look at.
    """

    __slots__ = ("kind", "face_id", "err", "reason")

    def __init__(self, kind, face_id, err, reason):
        self.kind = kind
        self.face_id = face_id
        self.err = err
        self.reason = reason

    def as_dict(self):
        return {"kind": self.kind, "face_id": self.face_id,
                "err": None if self.err is None else list(self.err),
                "reason": self.reason}


class AttentionSelector(object):
    """Chooses one gaze target among remembered faces and recent speech."""

    def __init__(self, hfov_deg=65.0, vfov_deg=50.0, speaker_match_deg=20.0,
                 speech_memory_s=1.5, forget_s=1.0, min_dwell_s=0.8,
                 switch_margin=0.3, mutual_gaze_s=3.3, listen_gaze_s=3.0,
                 aversion_s=1.0, speak_gaze_s=2.0, speak_aversion_s=2.5,
                 aversion_yaw_deg=12.0, aversion_pitch_deg=-6.0,
                 face_score=1.0, speaker_bonus=2.0, voice_score=2.5,
                 novelty_bonus=1.5, novelty_tau_s=1.0, seed=0):
        if not (0.0 < hfov_deg < 180.0 and 0.0 < vfov_deg < 180.0):
            raise ValueError("field of view must be between 0 and 180 degrees")
        if min(speech_memory_s, forget_s, mutual_gaze_s, listen_gaze_s,
               aversion_s, speak_gaze_s, speak_aversion_s, novelty_tau_s) <= 0:
            raise ValueError("time constants must be positive")
        self.hfov_deg = hfov_deg
        self.vfov_deg = vfov_deg
        self.speaker_match_deg = speaker_match_deg
        self.speech_memory_s = speech_memory_s
        self.forget_s = forget_s
        self.min_dwell_s = min_dwell_s
        self.switch_margin = switch_margin
        self.mutual_gaze_s = mutual_gaze_s
        self.listen_gaze_s = listen_gaze_s
        self.aversion_s = aversion_s
        self.speak_gaze_s = speak_gaze_s
        self.speak_aversion_s = speak_aversion_s
        self.aversion_yaw_deg = aversion_yaw_deg
        self.aversion_pitch_deg = aversion_pitch_deg
        self.face_score = face_score
        self.speaker_bonus = speaker_bonus
        self.voice_score = voice_score
        self.novelty_bonus = novelty_bonus
        self.novelty_tau_s = novelty_tau_s
        self._rng = random.Random(seed)
        self.t = 0.0
        self._faces = {}      # id -> {"yaw", "pitch", "first", "last"} (room frame)
        self._speech = None   # {"yaw", "t"} (room frame)
        self._target = None   # ("face", id) or ("voice", None)
        self._target_since = 0.0
        self._contact = 0.0   # seconds of the current look
        self._avert_until = None
        self._avert_off = (0.0, 0.0)
        self._self_speaking = False

    # ----- public -------------------------------------------------------
    def faces(self):
        """Remembered faces: id -> (room yaw, room pitch)."""
        return dict((fid, (r["yaw"], r["pitch"])) for fid, r in self._faces.items())

    def speaker(self):
        """Id of the face matched to recent speech, or None."""
        return self._match_speaker()

    def step(self, dt, head_yaw, head_pitch, faces=(), sound=None,
             self_speaking=False):
        """Advance by dt seconds and return a Decision.

        faces: iterable of (face_id, x, y) image positions seen this tick.
        sound: None, or a dict with "speech" (bool) and either "yaw_err"
        (degrees, head frame) or "doa" (radians, Reachy Mini get_DoA()
        convention: 0 = left, pi/2 = front, pi = right). Never MV2's own voice.
        self_speaking: True while MV2 himself is talking.
        """
        if not dt > 0:
            raise ValueError("dt must be positive")
        self.t += dt
        t = self.t
        self_speaking = bool(self_speaking)
        started = self_speaking and not self._self_speaking
        stopped = self._self_speaking and not self_speaking
        self._self_speaking = self_speaking
        for fid, x, y in faces:
            yaw_err, pitch_err = image_to_angles(x, y, self.hfov_deg, self.vfov_deg)
            rec = self._faces.get(fid)
            if rec is None:
                rec = {"first": t}
                self._faces[fid] = rec
            rec["yaw"] = head_yaw + yaw_err
            rec["pitch"] = head_pitch + pitch_err
            rec["last"] = t
        for fid in [f for f, r in self._faces.items() if t - r["last"] > self.forget_s]:
            del self._faces[fid]
        if sound is not None and sound.get("speech"):
            if "yaw_err" in sound:
                s_err = float(sound["yaw_err"])
            else:
                s_err = doa_to_yaw_err(float(sound["doa"]))
            self._speech = {"yaw": head_yaw + s_err, "t": t}
        if self._speech is not None and t - self._speech["t"] > self.speech_memory_s:
            self._speech = None

        speaker = self._match_speaker()
        candidates = [("face", fid) for fid in sorted(self._faces, key=str)]
        if self._speech is not None and speaker is None:
            candidates.append(("voice", None))
        if not candidates:
            self._set_target(None)
            return Decision("none", None, None, "nothing to look at")

        scores = [self._score(c, speaker) for c in candidates]
        best = candidates[scores.index(max(scores))]
        current = self._target if self._target in candidates else None
        if current is None:
            self._set_target(best)
        elif best != current:
            if (t - self._target_since >= self.min_dwell_s
                    and self._score(best, speaker) > self._score(current, speaker)):
                self._set_target(best)

        kind, fid = self._target
        if kind == "voice":
            err = (wrap_deg(self._speech["yaw"] - head_yaw), 0.0 - head_pitch)
            return Decision("voice", None, err, "turning toward a voice")
        rec = self._faces[fid]
        is_speaker = fid == speaker
        if stopped:
            # Finishing an utterance: look back at the listener now.
            self._avert_until = None
            self._contact = 0.0
        if self._avert_until is not None and t >= self._avert_until:
            self._avert_until = None
            self._contact = 0.0
        if started:
            # Starting an utterance: glance away first.
            self._begin_avert(t, self.speak_aversion_s)
        if self._avert_until is not None:
            return self._avert_decision(fid, rec, head_yaw, head_pitch)
        if self_speaking:
            limit, away = self.speak_gaze_s, self.speak_aversion_s
        elif is_speaker:
            limit, away = self.listen_gaze_s, self.aversion_s
        else:
            limit, away = self.mutual_gaze_s, self.aversion_s
        if self._contact >= limit:
            self._begin_avert(t, away)
            return self._avert_decision(fid, rec, head_yaw, head_pitch)
        self._contact += dt
        err = (wrap_deg(rec["yaw"] - head_yaw), rec["pitch"] - head_pitch)
        if self_speaking:
            reason = "talking to them"
        elif is_speaker:
            reason = "listening to the speaker"
        elif t - rec["first"] < 2.0 * self.novelty_tau_s:
            reason = "someone new"
        else:
            reason = "looking at a face"
        return Decision("face", fid, err, reason)

    # ----- internals ----------------------------------------------------
    def _set_target(self, target):
        if target != self._target:
            self._target = target
            self._target_since = self.t
            self._contact = 0.0
            self._avert_until = None

    def _begin_avert(self, t, seconds):
        side = self._rng.choice((-1.0, 1.0))
        self._avert_off = (side * self.aversion_yaw_deg, self.aversion_pitch_deg)
        self._avert_until = t + seconds

    def _avert_decision(self, fid, rec, head_yaw, head_pitch):
        err = (wrap_deg(rec["yaw"] + self._avert_off[0] - head_yaw),
               rec["pitch"] + self._avert_off[1] - head_pitch)
        return Decision("avert", fid, err, "glancing away")

    def _match_speaker(self):
        if self._speech is None:
            return None
        best, best_d = None, None
        for fid in sorted(self._faces, key=str):
            d = abs(wrap_deg(self._faces[fid]["yaw"] - self._speech["yaw"]))
            if d <= self.speaker_match_deg and (best_d is None or d < best_d):
                best, best_d = fid, d
        return best

    def _score(self, cand, speaker):
        kind, fid = cand
        if kind == "voice":
            score = self.voice_score
        else:
            rec = self._faces[fid]
            score = self.face_score
            if fid == speaker:
                score += self.speaker_bonus
            age = self.t - rec["first"]
            score += self.novelty_bonus * math.exp(-age / self.novelty_tau_s)
        if cand == self._target:
            score += self.switch_margin
        return score
