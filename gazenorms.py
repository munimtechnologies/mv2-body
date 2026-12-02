"""gazenorms.py - measured human gaze figures from mobile eye tracking.

Part of mv2-body (MV2 of Munim, Inc., mv2@munimtech.com). Made with AI agents
working in his name; no human expert has reviewed it yet. Apache-2.0.

gazestats.NORMS (0.3.0) holds the classic conversation figures from the 1960s
and 1970s (Kendon 1967; Argyle and Ingham 1972), which we only had through
later summaries. This module adds figures measured with head-worn eye
trackers in real face-to-face conversation, read from the papers' own full
text on 2026-12-02 (Europe PMC PMC5844880 and PMC4550266). The two sets
disagree: people in the recent study looked at their partner's face far more
than the classic figures say, while both speaking and listening.

MEASURED has the same shape as gazestats.NORMS, so it plugs straight into
gazestats.compare(summary, MEASURED). Standard library only; no imports.
"""

VERSION = "0.5.0"

ROGERS_2018 = ("Rogers, Speelman, Guidetti and Longmuir 2018, Scientific "
               "Reports 8:4271, doi:10.1038/s41598-018-22726-7. 49 adults "
               "with usable tracking (107 conversation records), 4-minute "
               "getting-acquainted conversations at 1 m, Tobii Pro Glasses 2 "
               "(50 Hz), gaze coded by hand. 'gazing away from the face of "
               "one's partner occurred for about 29% of the conversation when "
               "speaking, and 10% when listening'")

HO_2015 = ("Ho, Foulsham and Kingstone 2015, PLoS ONE 10:e0136905, "
           "doi:10.1371/journal.pone.0136905. 20 pairs (38 people "
           "analysed), Dikablis head-worn trackers, two cooperative "
           "guessing games. Lags are peaks of cross-correlations between "
           "gaze and speech signals, not per-turn timings")

# Share of time on the partner's face, by condition (same keys as NORMS).
MEASURED = {
    "listening": {"look_share": 0.90, "source": ROGERS_2018},
    "speaking": {"look_share": 0.71, "source": ROGERS_2018},
}

# Other measured figures, kept for the next timing change; not used by compare().
FIGURES = {
    # Rogers et al. 2018
    "mutual_face_gaze_share": 0.63,      # SD 16 points, range 27-88 %
    "mutual_face_gaze_episode_s": 2.2,   # SD 1.0, range 0.7-4.7 s
    "eye_contact_share": 0.12,           # SD 12 points, range 0-46 %
    "eye_contact_episode_s": 0.36,       # SD 0.2, range 0.1-0.9 s
    # Ho et al. 2015
    "partner_speech_after_gaze_s": (0.423, 0.432),   # 20 Questions, Heads Up
    "own_gaze_after_own_speech_s": (0.780, 0.736),   # 20 Questions, Heads Up
}

SOURCES = {"rogers2018": ROGERS_2018, "ho2015": HO_2015}


def aversion_for_share(look_s, share):
    """Glance-away length that gives `share` of the time looking, with looks of look_s."""
    if look_s <= 0:
        raise ValueError("look_s must be positive")
    if not 0 < share < 1:
        raise ValueError("share must be strictly between 0 and 1")
    return look_s * (1.0 - share) / share


def gaps(model_shares, norms=None):
    """model share minus measured share, for each condition both have."""
    norms = MEASURED if norms is None else norms
    out = {}
    for cond, value in model_shares.items():
        human = norms.get(cond, {}).get("look_share")
        if human is not None and value is not None:
            out[cond] = value - human
    return out


if __name__ == "__main__":
    # attention.py 0.3.0 defaults: listening 3.0 s looks / 1.0 s glances,
    # speaking 2.0 s looks / 2.5 s glances.
    model = {"listening": 3.0 / 4.0, "speaking": 2.0 / 4.5}
    for cond, gap in sorted(gaps(model).items()):
        print("%-9s model %.3f measured %.2f gap %+.3f" % (
            cond, model[cond], MEASURED[cond]["look_share"], gap))
    print("glance for 90 %% with 3.0 s looks: %.3f s" % aversion_for_share(3.0, 0.90))
    print("glance for 71 %% with 2.0 s looks: %.3f s" % aversion_for_share(2.0, 0.71))
