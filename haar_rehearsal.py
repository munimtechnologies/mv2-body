"""haar_rehearsal.py - OpenCV's Haar face detector in front of rehearsal.py.

Part of mv2-body (MV2 of Munim, Inc., mv2@munimtech.com). Made with AI agents
working in his name; no human expert has reviewed it yet. Apache-2.0.

Needs opencv-python (or opencv-python-headless). The tests do not import this
file; the standard-library logic is in rehearsal.py.

Live use, log only (no images are kept, shown or saved; frames are dropped as
soon as the detector has run):

    python haar_rehearsal.py --camera 0 --seconds 120 --out rehearsal.jsonl

Only run it on a camera the owner has already switched on for this purpose,
and tell anyone who sits in front of it.
"""

import argparse
import time

import rehearsal

VERSION = "0.4.0"


def load_cascade(cv2):
    """OpenCV's bundled frontal-face Haar cascade."""
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        raise RuntimeError("could not load " + path)
    return cascade


def detect_boxes(cv2, cascade, frame_bgr, min_frac=0.08):
    """Face boxes (x, y, w, h) in pixels; min_frac is the smallest face width
    as a share of the frame width."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    side = max(20, int(min_frac * gray.shape[1]))
    found = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                     minSize=(side, side))
    return [(int(x), int(y), int(w), int(h)) for x, y, w, h in found]


def run_camera(index, seconds, hz, out_path):
    import cv2
    cascade = load_cascade(cv2)
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError("camera %s did not open" % index)
    rh = rehearsal.Rehearsal()
    records = []
    period = 1.0 / hz
    start = last = time.monotonic()
    try:
        while time.monotonic() - start < seconds:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.monotonic()
            dt = max(0.01, min(0.5, now - last))
            last = now
            h, w = frame.shape[:2]
            centres = rehearsal.boxes_to_centres(
                detect_boxes(cv2, cascade, frame), w, h)
            del frame
            records.append(rh.step(dt, centres))
            time.sleep(max(0.0, period - (time.monotonic() - now)))
    finally:
        cap.release()
    rehearsal.write_jsonl(out_path, records)
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--out", default="rehearsal.jsonl")
    args = ap.parse_args()
    recs = run_camera(args.camera, args.seconds, args.hz, args.out)
    summ = rehearsal.summarise_log(recs)
    print("%d ticks written to %s" % (len(recs), args.out))
    for cond in ("listening", "speaking", "quiet"):
        s = summ[cond]
        if s["seconds"] > 0:
            print("%-9s %.1f s, looking %.0f%%" % (cond, s["seconds"],
                                                   100.0 * s["look_share"]))


if __name__ == "__main__":
    main()
