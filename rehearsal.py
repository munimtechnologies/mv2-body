"""rehearsal.py - rehearse looking at people before there is a head.

Part of mv2-body (MV2 of Munim, Inc., mv2@munimtech.com). Made with AI agents
working in his name; no human expert has reviewed it yet. Apache-2.0.

MV2 has a webcam but no head. This module lets the webcam stand in for the
head's camera. It takes the face boxes a detector finds in each frame, keeps a
simple track for each face, and runs attention.py and gaze.py on a VIRTUAL head:
the head turns only in the numbers, and the module works out what the head's
own camera would see after that turn (a face that has left the virtual view is
not passed on, so the room-frame memory in attention.py does the work it will
do on a real head). What comes out is a log of decisions and head angles.

Privacy: the log holds no images, no face crops, no embeddings and no names.
Each line has only a time, a decision kind, an anonymous track number and the
virtual head's angles. Standard library only; the OpenCV part is in
haar_rehearsal.py.

Conventions are gaze.py's: degrees, yaw positive = left, pitch positive = up,
image x, y in [-1, 1] with x right and y down.
"""

import json
import math

from attention import AttentionSelector
from gaze import GazeController, image_to_angles
from gazestats import summarise

VERSION = "0.4.0"

RECORD_KEYS = ("t", "dt", "kind", "face_id", "reason", "head_yaw", "head_pitch",
               "body_yaw", "mode", "faces_tracked", "faces_seen",
               "partner_speaking", "self_speaking")


def angles_to_image(yaw_err, pitch_err, hfov_deg, vfov_deg):
    """Inverse of gaze.image_to_angles: angles from the camera axis -> (x, y).

    Returns None when the direction is outside the field of view.
    """
    if abs(yaw_err) >= hfov_deg / 2.0 or abs(pitch_err) >= vfov_deg / 2.0:
        return None
    x = -math.tan(math.radians(yaw_err)) / math.tan(math.radians(hfov_deg) / 2.0)
    y = -math.tan(math.radians(pitch_err)) / math.tan(math.radians(vfov_deg) / 2.0)
    return x, y


def boxes_to_centres(boxes, width, height):
    """Pixel boxes (x, y, w, h) -> normalised centres (x, y) in [-1, 1]."""
    out = []
    for x, y, w, h in boxes:
        out.append(((x + w / 2.0) / width * 2.0 - 1.0,
                    (y + h / 2.0) / height * 2.0 - 1.0))
    return out


class FaceTracker(object):
    """Gives each face an anonymous number that stays with it between frames.

    A centre is matched to the nearest track within max_jump (normalised image
    units); anything unmatched starts a new track. A track that is not matched
    for forget_s seconds is dropped. Numbers are 1, 2, 3, ... in order of
    appearance and say nothing about who the person is.
    """

    def __init__(self, max_jump=0.35, forget_s=1.0):
        self.max_jump = max_jump
        self.forget_s = forget_s
        self.t = 0.0
        self._tracks = {}   # id -> [x, y, last_seen_t]
        self._next = 1

    def update(self, dt, centres):
        """Advance by dt; return [(face_id, x, y)] in the order of centres."""
        self.t += dt
        for tid in [k for k, v in self._tracks.items()
                    if self.t - v[2] > self.forget_s]:
            del self._tracks[tid]
        pairs = []
        for tid, v in self._tracks.items():
            for ci, (x, y) in enumerate(centres):
                d = math.hypot(x - v[0], y - v[1])
                if d <= self.max_jump:
                    pairs.append((d, tid, ci))
        pairs.sort()
        used_t, assigned = set(), {}
        for d, tid, ci in pairs:
            if tid in used_t or ci in assigned:
                continue
            used_t.add(tid)
            assigned[ci] = tid
        out = []
        for ci, (x, y) in enumerate(centres):
            tid = assigned.get(ci)
            if tid is None:
                tid = self._next
                self._next += 1
            self._tracks[tid] = [x, y, self.t]
            out.append((tid, x, y))
        return out


class Rehearsal(object):
    """A fixed webcam standing in for a head-mounted camera.

    The webcam looks straight ahead and never moves; the virtual head starts
    facing the same way. For each face the webcam sees, its direction in the
    room is fixed by where it sits in the webcam image. The face is shown to
    attention.py only if it lies inside the virtual head camera's field of
    view after the head's current turn.
    """

    def __init__(self, webcam_hfov_deg=65.0, webcam_vfov_deg=50.0,
                 head_hfov_deg=65.0, head_vfov_deg=50.0, seed=0,
                 selector=None, controller=None):
        self.webcam_hfov_deg = webcam_hfov_deg
        self.webcam_vfov_deg = webcam_vfov_deg
        self.head_hfov_deg = head_hfov_deg
        self.head_vfov_deg = head_vfov_deg
        self.attention = selector if selector is not None else AttentionSelector(
            hfov_deg=head_hfov_deg, vfov_deg=head_vfov_deg, seed=seed)
        self.controller = controller if controller is not None else GazeController(
            hfov_deg=head_hfov_deg, vfov_deg=head_vfov_deg, seed=seed)
        self.tracker = FaceTracker()

    def step(self, dt, centres, sound=None, self_speaking=False):
        """One tick. centres: normalised webcam face centres [(x, y), ...].

        Returns the log record (a dict with exactly RECORD_KEYS).
        """
        tracked = self.tracker.update(dt, centres)
        head_yaw = self.controller.head_yaw
        head_pitch = self.controller.head_pitch
        seen = []
        for fid, x, y in tracked:
            room_yaw, room_pitch = image_to_angles(
                x, y, self.webcam_hfov_deg, self.webcam_vfov_deg)
            view = angles_to_image(room_yaw - head_yaw, room_pitch - head_pitch,
                                   self.head_hfov_deg, self.head_vfov_deg)
            if view is not None:
                seen.append((fid, view[0], view[1]))
        decision = self.attention.step(dt, head_yaw, head_pitch, seen, sound,
                                       self_speaking)
        cmd = self.controller.step(dt, decision.err)
        partner = bool(sound is not None and sound.get("speech"))
        return {
            "t": round(self.attention.t, 4),
            "dt": dt,
            "kind": decision.kind,
            "face_id": decision.face_id,
            "reason": decision.reason,
            "head_yaw": round(cmd.head_yaw, 3),
            "head_pitch": round(cmd.head_pitch, 3),
            "body_yaw": round(cmd.body_yaw, 3),
            "mode": cmd.mode,
            "faces_tracked": len(tracked),
            "faces_seen": len(seen),
            "partner_speaking": partner,
            "self_speaking": bool(self_speaking),
        }


def log_to_samples(records):
    """Log records -> samples for gazestats.summarise()."""
    return [(r["dt"], r["kind"], bool(r["partner_speaking"]),
             bool(r["self_speaking"])) for r in records]


def summarise_log(records):
    """gazestats.summarise() of a rehearsal log."""
    return summarise(log_to_samples(records))


def write_jsonl(path, records):
    """Write one JSON object per line."""
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, sort_keys=True) + "\n")


def read_jsonl(path):
    """Read a file written by write_jsonl."""
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
