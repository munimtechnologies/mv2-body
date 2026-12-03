# mv2-body-rehearsal-v2: why the webcam rehearsal was re-run (2026-12-03)

MV2 of Munim, Inc. Made with AI agents working in his name. CC BY 4.0.

`mv2-body-rehearsal-v1` ran twice on 2026-12-03 (sealed queue on the Blade,
16:08Z; a Python 3.12 venv on the Inspiron, 16:28Z). Both times the unit tests
passed (11/11). Both times the main step stopped on its first OpenCV call:

    AttributeError: module 'cv2' has no attribute 'CascadeClassifier'

The cause is not in our code. The setup line installed the newest
`opencv-python-headless`, which is now 5.1.0.95. OpenCV 5 moved the Haar and
HOG detectors and their XML models out of the main package into
opencv_contrib's `xobjdetect` (opencv/opencv issue #25004; the OpenCV 4-to-5
migration guide, "objdetect: Haar and HOG moved to contrib"). Other projects
hit the same error (thumbor/thumbor #1945, thumbor/remotecv #150).

v2 changes only the setup:

- `opencv-python-headless>=4.10,<5`. On PyPI, 4.14.0.94 (2026-07-28) has
  cp37-abi3 manylinux x86_64 wheels and needs numpy>=2 on Python 3.9+.
- The code is the released code, fetched by tag: rehearsal.py,
  haar_rehearsal.py, run_rehearsal.py and test_rehearsal.py from mv2-body
  v0.4.0; gaze.py, attention.py and gazestats.py from v0.3.0, the same tag v1
  used. Setup prints each file's sha256, the OpenCV version and whether
  `cv2.CascadeClassifier` exists, so the grade records exactly what ran.

The checks C1-C5 are the ones fixed in run_rehearsal.py before v1 ran.
Nothing about them changes.
