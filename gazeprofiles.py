"""gazeprofiles.py - named look-and-glance timings for attention.py.

Part of mv2-body (MV2 of Munim, Inc., mv2@munimtech.com). Made with AI agents
working in his name; no human expert has reviewed it yet. Apache-2.0.

attention.py 0.3.0 times its looks to the classic conversation figures
(gazestats.NORMS). gazenorms.py 0.5.0 added figures measured with head-worn
eye trackers, which are much higher. This module does not change
attention.py. It offers both as named profiles, so either can be chosen when
an AttentionSelector is made:

    att = make_selector("classic")     # same as AttentionSelector()
    att = make_selector("measured")    # eye-tracker figures

How the "measured" profile is built (every number is checked in
test_gazeprofiles.py):

  * Share of time on the partner's face: 90 % while listening and 71 % while
    speaking (Rogers et al. 2018, gazenorms.MEASURED).
  * Speaking glance = 0.758 s, the mean of Ho et al.'s (2015) two lags
    between a speaker starting to talk and their own gaze toward the partner
    (0.780 s and 0.736 s; cross-correlation peaks, not per-turn timings).
    attention.py starts each utterance with one glance away of this length,
    so the head looks back about when Ho's speakers did. The speaking look
    then follows from the 71 % share: 0.758 * 0.71 / 0.29 = 1.856 s.
  * Listening: with attention.py's 3.0 s looks, 90 % needs 0.33 s glances.
    A Reachy Mini has no eyes, so the whole head has to turn about 13 degrees
    away and back (12 deg aside, 6 deg down). At the default 180 deg/s peak
    speed that round trip alone takes 0.28 s (glance_round_trip_s), leaving
    almost nothing to be seen as a glance. So glances get a floor,
    MIN_GLANCE_S = 0.5 s (our choice, not a measured figure), and the look is
    lengthened to keep the share: 0.5 * 0.9 / 0.1 = 4.5 s, inside the 2-7 s
    range of single gazes in Argyle and Ingham (1972).
  * Quiet (nobody talks): no measured figure exists for it, and attention.py
    uses one glance length for listening and quiet, so quiet takes the
    listening timing (4.5 s look, 0.5 s glance, 90 %).

Values are rounded to the millisecond. A controller stepped at dt rounds
looks and glances up to whole steps, so the share it shows can differ from
the nominal one (at dt = 0.25 s the measured speaking timing gives 2.0 s
looks and 1.0 s glances, 67 %; see the tests). Standard library only.
"""

import math

import gazenorms
from attention import AttentionSelector
from gaze import saccade_duration_s

VERSION = "0.6.0"

MIN_GLANCE_S = 0.5

# Mean of Ho et al. 2015's own-gaze-after-own-speech lags (two games).
HO_SPEAKING_LAG_S = round(sum(gazenorms.FIGURES["own_gaze_after_own_speech_s"]) / 2.0, 3)

TIMING_KEYS = ("listen_gaze_s", "aversion_s", "mutual_gaze_s",
               "speak_gaze_s", "speak_aversion_s")

# attention.py 0.3.0 defaults (Argyle and Ingham 1972; Kendon 1967; Binetti et al. 2016).
CLASSIC = {
    "listen_gaze_s": 3.0,
    "aversion_s": 1.0,
    "mutual_gaze_s": 3.3,
    "speak_gaze_s": 2.0,
    "speak_aversion_s": 2.5,
}


def timing_for_share(share, look_s, min_glance_s=MIN_GLANCE_S):
    """(look, glance) in seconds giving `share` of the time looking.

    Keeps look_s unless the glance would be shorter than min_glance_s; then
    the glance is set to min_glance_s and the look lengthened to keep the share.
    """
    if min_glance_s < 0:
        raise ValueError("min_glance_s must not be negative")
    glance = gazenorms.aversion_for_share(look_s, share)
    if glance < min_glance_s:
        glance = float(min_glance_s)
        look_s = glance * share / (1.0 - share)
    return look_s, glance


def look_for_glance(glance_s, share):
    """Look length that gives `share` of the time looking, with glances of glance_s."""
    if glance_s <= 0:
        raise ValueError("glance_s must be positive")
    if not 0 < share < 1:
        raise ValueError("share must be strictly between 0 and 1")
    return glance_s * share / (1.0 - share)


def glance_round_trip_s(aversion_yaw_deg=12.0, aversion_pitch_deg=-6.0, max_speed_dps=180.0):
    """Seconds a head needs to saccade to the glance point and back (gaze.py timing)."""
    amplitude = math.hypot(aversion_yaw_deg, aversion_pitch_deg)
    return 2.0 * saccade_duration_s(amplitude, max_speed_dps)


def measured_timing(min_glance_s=MIN_GLANCE_S):
    """The "measured" profile's timing, rounded to the millisecond."""
    listen = gazenorms.MEASURED["listening"]["look_share"]
    speak = gazenorms.MEASURED["speaking"]["look_share"]
    listen_look, glance = timing_for_share(listen, 3.0, min_glance_s)
    speak_glance = HO_SPEAKING_LAG_S
    speak_look = look_for_glance(speak_glance, speak)
    return {
        "listen_gaze_s": round(listen_look, 3),
        "aversion_s": round(glance, 3),
        "mutual_gaze_s": round(listen_look, 3),
        "speak_gaze_s": round(speak_look, 3),
        "speak_aversion_s": round(speak_glance, 3),
    }


PROFILES = {
    "classic": CLASSIC,
    "measured": measured_timing(),
}


def make_selector(profile="classic", **kwargs):
    """An AttentionSelector with a named profile's timing; kwargs override anything."""
    if profile not in PROFILES:
        raise ValueError("unknown profile %r; choose from %s" % (profile, sorted(PROFILES)))
    params = dict(PROFILES[profile])
    params.update(kwargs)
    return AttentionSelector(**params)


def shares(profile):
    """Nominal share of time looking, per condition, for a profile name or timing dict."""
    p = PROFILES[profile] if isinstance(profile, str) else profile
    return {
        "listening": p["listen_gaze_s"] / (p["listen_gaze_s"] + p["aversion_s"]),
        "quiet": p["mutual_gaze_s"] / (p["mutual_gaze_s"] + p["aversion_s"]),
        "speaking": p["speak_gaze_s"] / (p["speak_gaze_s"] + p["speak_aversion_s"]),
    }


if __name__ == "__main__":
    print("glance round trip at 180 deg/s: %.3f s" % glance_round_trip_s())
    for name in sorted(PROFILES):
        p = PROFILES[name]
        s = shares(name)
        print(name)
        print("  listening %.3f s look / %.3f s glance = %.1f %%" % (
            p["listen_gaze_s"], p["aversion_s"], 100 * s["listening"]))
        print("  quiet     %.3f s look / %.3f s glance = %.1f %%" % (
            p["mutual_gaze_s"], p["aversion_s"], 100 * s["quiet"]))
        print("  speaking  %.3f s look / %.3f s glance = %.1f %%" % (
            p["speak_gaze_s"], p["speak_aversion_s"], 100 * s["speaking"]))
