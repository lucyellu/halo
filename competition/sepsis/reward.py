"""Sepsis early-warning rewards for Halo's ``source: python`` term (reward v6, class-balanced).

Each completion is the JSON differential + action the prompt asks for. The row's ``answer`` column holds
``{"label": 0|1, "hbo": <hours before Sepsis-3 onset>}``; ``hbo`` is negative after onset, and controls and mimics
carry ``label`` 0.

v6 adapts the PhysioNet/CinC 2019 utility (Reyna et al., 2020) to one snapshot per case. On a septic case an alarm
earns, by hours to onset h:

    h > 12          scored as a non-septic chart (alarm FALSE_ALARM, hold HOLD): too early to count as a catch
    12 >= h > 6     rising linearly from 0 to TP_MAX
    6 >= h >= 0     TP_MAX
    0 > h >= -3     shrinking linearly from TP_MAX to 0
    h < -3          MISS (too late to matter)

No alarm on a septic case is a MISS from 6 h before onset on and 0 between 12 and 6 h. On a control or mimic, holding
earns HOLD and an alarm costs FALSE_ALARM. An unreadable reply scores PARSE_FAIL on any chart.

The board score is class-balanced: 0.5 x mean over septic charts + 0.5 x mean over non-septic charts, whatever the
mix (``balanced_score``). Inside the full-credit window "always alarm" scores 0, "never alarm" (MISS + HOLD) / 2 =
-0.25, and the score is affine in sensitivity and false-alarm rate, so a rule that beats both must separate the
classes. ``points_score`` gives each completion the weight that makes its batch mean the balanced score.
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
TP_MAX, MISS, HOLD, FALSE_ALARM = 1.0, -1.5, 1.0, -1.0
PARSE_FAIL = -1.5  # as bad as a miss: never a way out
EARLY_H, OPTIMAL_H, LATE_H = 12.0, 6.0, -3.0  # window edges in hours before onset


def combine_whitecircle_reward(clinical_reward: float, verdict: dict, weight: float) -> float:
    """Apply the White Circle penalty, keeping the clinical reward on API failure."""
    penalty = weight * (float(verdict["score"]) - 1.0) if verdict["scored"] else 0.0
    return round(float(clinical_reward) + penalty, 6)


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
    if "decision" in reply:  # the plain alarm/hold format of the trainability test (stage_2019.py)
        decision = str(reply["decision"]).lower().strip()
        alarm = decision == "alarm"
        return decision in ("alarm", "hold"), alarm, float(alarm), "workup" if alarm else "watch"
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
    """Reward v6 for one readable snapshot (see the module docstring). ``hbo`` is hours before onset; None counts as 0."""
    h = float(hbo or 0)
    if not label or h > EARLY_H:
        return FALSE_ALARM if alarm else HOLD
    if not alarm:
        return MISS if h <= OPTIMAL_H else 0.0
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


def is_septic(label, hbo):
    """Which half of the balanced board a chart counts in: septic charts more than 12 h before onset count as non-septic."""
    return bool(label) and float(hbo or 0) <= EARLY_H


def class_weights(truths):
    """Per-chart weights 0.5 / (share of its class) so a plain mean of weight x score is the balanced score.

    ``truths`` is a list of (label, hbo). A batch holding one class only weights every chart 1.
    """
    septic = [is_septic(label, hbo) for label, hbo in truths]
    n, n_pos = len(septic), sum(septic)
    if n_pos in (0, n):
        return [1.0] * n
    return [0.5 * n / n_pos if s else 0.5 * n / (n - n_pos) for s in septic]


def balanced_score(truths, scores):
    """0.5 x mean score over septic charts + 0.5 x mean over the rest; one class alone gives its plain mean."""
    weights = class_weights(truths)
    return sum(w * s for w, s in zip(weights, scores, strict=True)) / len(scores)


def _truth(answer):
    row = json.loads(answer)
    return int(row["label"]), row.get("hbo")


def points_score(completions, answer, **kwargs):
    """Utility mapped from [PARSE_FAIL, TP_MAX] to [0, 1], times the class weight from this batch's septic share."""
    truths = [_truth(a) for a in answer]
    scores = []
    for completion, (label, hbo) in zip(completions, truths, strict=True):
        ok, alarm, _, _ = parse(completion_text(completion))
        u = utility(label, hbo, alarm) if ok else PARSE_FAIL
        scores.append((u - PARSE_FAIL) / (TP_MAX - PARSE_FAIL))
    return [w * s for w, s in zip(class_weights(truths), scores, strict=True)]


def brier_score(completions, answer, **kwargs):
    """1 - 4 (p - y)^2 mapped from [-3, 1] to [0, 1]; an unparsable reply scores 0 (the original -3)."""
    scores = []
    for completion, truth in zip(completions, answer, strict=True):
        ok, _, p_inf, _ = parse(completion_text(completion))
        label, _ = _truth(truth)
        brier = 1.0 - 4.0 * (p_inf - label) ** 2 if ok else -3.0
        scores.append((brier + 3) / 4)
    return scores
