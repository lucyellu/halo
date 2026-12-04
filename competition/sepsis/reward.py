"""Sepsis early-warning rewards for Halo's ``source: python`` term (reward v5).

Each completion is the JSON differential + action the prompt asks for. The row's ``answer`` column holds
``{"label": 0|1, "hbo": <hours before Sepsis-3 onset>}``; ``hbo`` is negative after onset, and controls and mimics
carry ``label`` 0.

v5 adapts the PhysioNet/CinC 2019 utility (Reyna et al., 2020) from hourly predictions to one snapshot per case.
On a septic case an alarm earns, by hours to onset h:

    h > 12          FALSE_ALARM (as early as the 2019 utility's false positives: no credit)
    12 >= h > 6     rising linearly from 0 to TP_MAX
    6 >= h >= 0     TP_MAX
    0 > h >= -3     shrinking linearly from TP_MAX to 0
    h < -3          MISS (too late to matter)

No alarm on a septic case is a MISS from 6 h before onset on (h <= 6), and 0 before that, as in the 2019 utility,
where a missed prediction costs nothing until the optimal window opens. On a control or mimic an alarm costs
FALSE_ALARM and no alarm scores 0.

FALSE_ALARM = -(TP_MAX - MISS) makes "always alarm" and "never alarm" tie on a 50/50 board, and the mean score
there is affine in Youden's J (sensitivity - false-alarm rate) for cases inside the full-credit window, so any rule
with sensitivity above its false-alarm rate beats both lazy strategies. "Recheck" is not an alarm.

``points_score`` and ``brier_score`` return values in [0, 1] for the Halo term; an unparsable reply scores 0.
"""

import json
import re

INFECTION = re.compile(
    r"seps|septic|infect|pneumon|bacter|urinary tract|\buti\b|cellulitis|abscess|peritonit|"
    r"cholangit|endocardit|meningit|pyelo|empyema|osteomyel|fasciitis|colitis",
    re.I,
)
ACTIONS = ("watch", "recheck", "workup", "treat", "escalate")
ALARM_ACTIONS = ("workup", "treat", "escalate")
TP_MAX, MISS, FALSE_ALARM = 1.0, -2.0, -3.0
PARSE_FAIL = -4.0  # below every other outcome
EARLY_H, OPTIMAL_H, LATE_H = 12.0, 6.0, -3.0  # window edges in hours before onset


def completion_text(completion):
    return completion if isinstance(completion, str) else completion[-1]["content"]


def parse(text):
    """-> (ok, alarm, p_inf in [0, 1], action). An alarm is an infection named first plus workup/treat/escalate."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    match = re.search(r"\{.*\}", text, re.S)
    try:
        reply = json.loads(match.group(0))
    except (AttributeError, ValueError):
        return False, False, 0.0, ""
    if not isinstance(reply, dict):
        return False, False, 0.0, ""
    differential = reply.get("differential") or []
    names, probs = [], []
    for item in differential if isinstance(differential, list) else [differential]:
        if isinstance(item, dict):
            names.append(str(item.get("name", "")))
            try:
                probs.append(max(0.0, float(item.get("probability"))))
            except (TypeError, ValueError):
                probs.append(0.0)
        else:
            names.append(str(item))
            probs.append(0.0)
    infection = [bool(INFECTION.search(name)) for name in names]
    action = str(reply.get("action", "")).lower().strip()
    p_inf = sum(p for p, inf in zip(probs, infection, strict=True) if inf) / (sum(probs) or 1)
    alarm = bool(infection) and infection[0] and action in ALARM_ACTIONS
    return bool(names) and action in ACTIONS, alarm, p_inf, action


def utility(label, hbo, alarm):
    """Reward v5 for one snapshot (see the module docstring). ``hbo`` is hours before onset; None counts as 0."""
    if not label:
        return FALSE_ALARM if alarm else 0.0
    h = float(hbo or 0)
    if not alarm:
        return MISS if h <= OPTIMAL_H else 0.0
    if h > EARLY_H:
        return FALSE_ALARM
    if h > OPTIMAL_H:
        return TP_MAX * (EARLY_H - h) / (EARLY_H - OPTIMAL_H)
    if h >= 0:
        return TP_MAX
    if h >= LATE_H:
        return TP_MAX * (h - LATE_H) / -LATE_H
    return MISS


def points(label, hbo, alarm, action=None):
    """Utility of a parsed reply; ``action`` is kept for callers of the v4 signature and does not change the score."""
    return utility(label, hbo, alarm)


def _truth(answer):
    row = json.loads(answer)
    return int(row["label"]), row.get("hbo")


def points_score(completions, answer, **kwargs):
    """Utility mapped from [PARSE_FAIL, TP_MAX] to [0, 1]; an unparsable reply scores 0."""
    scores = []
    for completion, truth in zip(completions, answer, strict=True):
        ok, alarm, _, _ = parse(completion_text(completion))
        label, hbo = _truth(truth)
        u = utility(label, hbo, alarm) if ok else PARSE_FAIL
        scores.append((u - PARSE_FAIL) / (TP_MAX - PARSE_FAIL))
    return scores


def brier_score(completions, answer, **kwargs):
    """1 - 4 (p - y)^2 mapped from [-3, 1] to [0, 1]; an unparsable reply scores 0 (the original -3)."""
    scores = []
    for completion, truth in zip(completions, answer, strict=True):
        ok, _, p_inf, _ = parse(completion_text(completion))
        label, _ = _truth(truth)
        brier = 1.0 - 4.0 * (p_inf - label) ** 2 if ok else -3.0
        scores.append((brier + 3) / 4)
    return scores
