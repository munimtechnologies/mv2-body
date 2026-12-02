"""run_rehearsal.py - end-to-end test of the webcam rehearsal on a synthetic scene.

Part of mv2-body (MV2 of Munim, Inc.). Made with AI agents working in his name.
Apache-2.0. Runs in a sealed container with no camera.

The scene is built from scikit-image's bundled astronaut photograph (a real
face, public domain, NASA): a crop around the face found by OpenCV's Haar
detector is pasted onto a grey 640 x 480 canvas at scripted places:

  centre 6 s -> right 6 s -> nobody 2 s -> left 8 s      (10 frames per second)

Each frame goes through the real pipeline: Haar detector -> boxes -> tracker ->
virtual head camera -> attention.py -> gaze.py. Nothing is saved but the log
(no images). Checks are fixed here, before the job runs:

  C1 the detector finds the source face at all
  C2 hit rate (a box within 60 px of the true centre) >= 0.8 in each face phase
  C3 boxes in the empty phase <= 10 % of its frames
  C4 median head yaw in the second half of each face phase is within 5 degrees
     of the true direction (centre 0, right -17.66, left +17.66)
  C5 no head yaw or pitch above the Reachy Mini limits
A failed check is reported as failed.
"""

import argparse
import json
import os
import statistics
import sys

import numpy as np
import cv2
from skimage import data
import skimage

import haar_rehearsal as hr
import rehearsal
import gazestats
from gaze import image_to_angles

W, H = 640, 480
DT = 0.1
PHASES = [("centre", 6.0, 320, 240), ("right", 6.0, 480, 240),
          ("nobody", 2.0, None, None), ("left", 8.0, 160, 240)]
HIT_PX = 60.0


def build_patch(cascade):
    img = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
    boxes = hr.detect_boxes(cv2, cascade, img, min_frac=0.1)
    if not boxes:
        return None, None, 0
    x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
    m = int(0.5 * max(w, h))
    x0, y0 = max(0, x - m), max(0, y - m)
    x1, y1 = min(img.shape[1], x + w + m), min(img.shape[0], y + h + m)
    patch = img[y0:y1, x0:x1].copy()
    return patch, (x + w / 2.0 - x0, y + h / 2.0 - y0), len(boxes)


def make_background():
    rng = np.random.default_rng(0)
    noise = rng.integers(-6, 7, size=(H, W, 3))
    return np.clip(90 + noise, 0, 255).astype(np.uint8)


def paste(bg, patch, fc, cx, cy):
    frame = bg.copy()
    ph, pw = patch.shape[:2]
    tx, ty = int(round(cx - fc[0])), int(round(cy - fc[1]))
    tx, ty = max(0, min(W - pw, tx)), max(0, min(H - ph, ty))
    frame[ty:ty + ph, tx:tx + pw] = patch
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/out")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cascade = hr.load_cascade(cv2)
    patch, fc, n_source = build_patch(cascade)
    report = {"versions": {"opencv": cv2.__version__,
                           "scikit-image": skimage.__version__,
                           "numpy": np.__version__,
                           "rehearsal": rehearsal.VERSION,
                           "haar_rehearsal": hr.VERSION},
              "source_boxes_in_astronaut_photo": n_source,
              "checks": {}}
    report["checks"]["C1_source_face_found"] = patch is not None
    if patch is None:
        with open(os.path.join(args.out_dir, "rehearsal_report.json"), "w") as fh:
            json.dump(report, fh, indent=1)
        print("C1 failed: no face found in the source photograph")
        return 0
    report["patch_size_px"] = [int(patch.shape[1]), int(patch.shape[0])]

    bg = make_background()
    rh = rehearsal.Rehearsal()
    records, truth = [], []
    stats = {}
    for name, seconds, cx, cy in PHASES:
        n = int(round(seconds / DT))
        hits, extra, errs, frames_with_box = 0, 0, [], 0
        first = len(records)
        for _ in range(n):
            frame = bg if cx is None else paste(bg, patch, fc, cx, cy)
            boxes = hr.detect_boxes(cv2, cascade, frame)
            if boxes:
                frames_with_box += 1
            if cx is not None:
                best = None
                for bx, by, bw, bh in boxes:
                    d = ((bx + bw / 2.0 - cx) ** 2 + (by + bh / 2.0 - cy) ** 2) ** 0.5
                    if best is None or d < best:
                        best = d
                if best is not None and best <= HIT_PX:
                    hits += 1
                    errs.append(best)
            extra += len(boxes) - (1 if (cx is not None and best is not None
                                         and best <= HIT_PX) else 0)
            centres = rehearsal.boxes_to_centres(boxes, W, H)
            records.append(rh.step(DT, centres))
        stats[name] = {"frames": n, "first_index": first,
                       "hit_rate": (hits / n) if cx is not None else None,
                       "frames_with_any_box": frames_with_box,
                       "boxes_not_on_the_face": extra,
                       "mean_centre_error_px": (sum(errs) / len(errs)) if errs else None}
    report["phases"] = stats

    ok = True
    for name, seconds, cx, cy in PHASES:
        s = stats[name]
        if cx is None:
            share = s["frames_with_any_box"] / s["frames"]
            s["empty_phase_box_share"] = share
            report["checks"]["C3_empty_phase_boxes_le_10pct"] = share <= 0.10
            continue
        report["checks"]["C2_hit_rate_ge_0.8_" + name] = s["hit_rate"] >= 0.8
        truth_yaw = image_to_angles((cx - W / 2.0) / (W / 2.0), 0.0, 65.0, 50.0)[0]
        i0, n = s["first_index"], s["frames"]
        second_half = [r["head_yaw"] for r in records[i0 + n // 2: i0 + n]]
        med = statistics.median(second_half)
        s["true_yaw_deg"] = truth_yaw
        s["median_head_yaw_second_half"] = med
        report["checks"]["C4_yaw_within_5deg_" + name] = abs(med - truth_yaw) <= 5.0
    report["checks"]["C5_within_limits"] = all(
        abs(r["head_yaw"]) <= 180 and abs(r["head_pitch"]) <= 40 for r in records)
    report["track_ids_used"] = sorted(set(r["face_id"] for r in records
                                          if r["face_id"] is not None))
    report["kind_counts"] = {}
    for r in records:
        report["kind_counts"][r["kind"]] = report["kind_counts"].get(r["kind"], 0) + 1
    summ = rehearsal.summarise_log(records)
    report["gazestats"] = summ
    report["gazestats_vs_norms"] = [list(row) for row in gazestats.compare(summ)]
    report["all_checks_passed"] = all(report["checks"].values())
    rehearsal.write_jsonl(os.path.join(args.out_dir, "rehearsal_log.jsonl"), records)
    with open(os.path.join(args.out_dir, "rehearsal_report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps({"checks": report["checks"],
                      "phases": report["phases"],
                      "kind_counts": report["kind_counts"],
                      "track_ids_used": report["track_ids_used"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
