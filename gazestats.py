"""gazestats.py - measure a gaze timeline against human conversation figures.

Part of mv2-body (MV2 of Munim, Inc., mv2@munimtech.com). Made with AI agents
working in his name; no human expert has reviewed it yet. Apache-2.0.

The body plan's stage-1 test is that people who sit with the head feel it is
attentive, not mechanical. This module is the measurable half of that test:
it takes a timeline of attention decisions and reports, separately for
listening, speaking and quiet stretches, the share of time spent looking at
the other person and the lengths of looks and glances away, next to the
published human figures in NORMS. It works the same on a scripted scene
(simulate_conversation), on a log from the webcam rehearsal, and later on the
real head. Standard library only.

A sample is (dt, kind, partner_speaking, self_speaking): kind is a Decision
kind from attention.py ("face", "avert", "voice" or "none"). Only time with a
face target ("face" or "avert") counts toward the shares; other time is
reported as other_s. Looks and glances that are cut off by a change of
condition or by the end of the timeline still count as bouts, so short
timelines bias bout lengths down.
"""

from attention import AttentionSelector

VERSION = "0.3.0"

CONDITIONS = ("listening", "speaking", "quiet")

# Human figures. Each entry names where it comes from and how it was checked.
NORMS = {
    "listening": {
        "look_share": 0.75,
        "mean_look_s": 3.0,
        "source": ("Argyle and Ingham 1972, Semiotica 6:32-49: about 75 % gaze "
                   "while listening, single gazes 2-7 s, about 3 s on average; "
                   "as summarised by Vertegaal et al., CHI 2001 and CHI 2002 "
                   "(original not re-read)"),
    },
    "speaking": {
        "look_share": 0.41,
        "look_share_alt": 0.50,
        "source": ("Argyle and Ingham 1972: about 41 % gaze while speaking "
                   "(via Vertegaal et al. 2001); Kendon 1967, Acta Psychologica "
                   "26:22-63: about 50 % during fluent speech, 20.3 % during "
                   "hesitant speech (via Degutyte and Astell 2021, Frontiers in "
                   "Psychology 12:616471)"),
    },
    "quiet": {
        "mean_look_s": 3.3,
        "source": ("Binetti et al. 2016, Royal Society Open Science 3:160086: "
                   "average preferred length of direct gaze about 3.3 s"),
    },
}


def condition(partner_speaking, self_speaking):
    """Name the conversational condition of one moment."""
    if self_speaking:
        return "speaking"
    if partner_speaking:
        return "listening"
    return "quiet"


def duty_cycle(look_s, away_s):
    """Share of time looking when looks of look_s alternate with away_s."""
    if look_s <= 0 or away_s <= 0:
        raise ValueError("look and away times must be positive")
    return look_s / (look_s + away_s)


def _mean(values):
    return sum(values) / len(values) if values else None


def summarise(samples):
    """Summarise a timeline; returns {condition: {...}, "other_s": seconds}."""
    acc = dict((c, {"seconds": 0.0, "look_s": 0.0, "looks": [], "aways": []})
               for c in CONDITIONS)
    other = 0.0
    run = None  # [condition, looking, seconds]

    def close():
        if run is not None:
            acc[run[0]]["looks" if run[1] else "aways"].append(run[2])

    for dt, kind, partner_speaking, self_speaking in samples:
        if dt <= 0:
            raise ValueError("dt must be positive")
        if kind not in ("face", "avert"):
            other += dt
            close()
            run = None
            continue
        cond = condition(partner_speaking, self_speaking)
        looking = kind == "face"
        a = acc[cond]
        a["seconds"] += dt
        if looking:
            a["look_s"] += dt
        if run is not None and run[0] == cond and run[1] == looking:
            run[2] += dt
        else:
            close()
            run = [cond, looking, dt]
    close()

    out = {"other_s": other}
    for c in CONDITIONS:
        a = acc[c]
        out[c] = {
            "seconds": a["seconds"],
            "look_share": a["look_s"] / a["seconds"] if a["seconds"] > 0 else None,
            "look_bouts": len(a["looks"]),
            "mean_look_s": _mean(a["looks"]),
            "away_bouts": len(a["aways"]),
            "mean_away_s": _mean(a["aways"]),
        }
    return out


def compare(summary, norms=None):
    """Rows of (condition, measure, model value, human value, model - human)."""
    norms = NORMS if norms is None else norms
    rows = []
    for c in CONDITIONS:
        for measure in ("look_share", "mean_look_s"):
            human = norms.get(c, {}).get(measure)
            model = summary[c][measure]
            if human is None or model is None:
                continue
            rows.append((c, measure, model, human, model - human))
    return rows


def simulate_conversation(turns, dt=0.25, selector=None):
    """Run attention.py through a scripted two-person conversation.

    The partner sits straight ahead and is always in view; the head is held
    still (open loop), so this measures decisions, not motion.
    turns: list of (who, seconds), who in "partner", "self" or "none".
    Returns a list of samples for summarise().
    """
    att = selector if selector is not None else AttentionSelector()
    face = [("partner", 0.0, 0.0)]
    samples = []
    for who, seconds in turns:
        if who not in ("partner", "self", "none"):
            raise ValueError("who must be 'partner', 'self' or 'none'")
        n = int(round(seconds / dt))
        partner = who == "partner"
        me = who == "self"
        sound = {"yaw_err": 0.0, "speech": True} if partner else None
        for _ in range(n):
            d = att.step(dt, 0.0, 0.0, face, sound, self_speaking=me)
            samples.append((dt, d.kind, partner, me))
    return samples


def default_report():
    """Analytic look shares of attention.py's defaults next to NORMS."""
    a = AttentionSelector()
    return {
        "listening": duty_cycle(a.listen_gaze_s, a.aversion_s),
        "quiet": duty_cycle(a.mutual_gaze_s, a.aversion_s),
        "speaking": duty_cycle(a.speak_gaze_s, a.speak_aversion_s),
    }


if __name__ == "__main__":
    script = [("partner", 20.0), ("self", 9.0), ("none", 8.6), ("partner", 12.0)]
    summ = summarise(simulate_conversation(script))
    for row in compare(summ):
        print("%-9s %-11s model %.3f human %.3f diff %+.3f" % row)
