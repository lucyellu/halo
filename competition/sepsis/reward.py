"""Sepsis early-warning rewards for Halo's ``source: python`` term, ported from the TRL run (``grpo_sepsis.py``).

Each completion is the JSON differential + action the prompt asks for. The row's ``answer`` column holds
``{"label": 0|1, "hbo": <hours before onset>}``. Both functions return scores in [0, 1]; with weights
points=2.0 and brier=2.0 they equal the original ``1.0 * points/10 + 0.5 * brier`` up to a constant, which the
GRPO group baseline removes.
"""

import json
import re

INFECTION = re.compile(
    r"seps|septic|infect|pneumon|bacter|urinary tract|\buti\b|cellulitis|abscess|peritonit|"
    r"cholangit|endocardit|meningit|pyelo|empyema|osteomyel|fasciitis|colitis",
    re.I,
)
ACTIONS = ("watch", "recheck", "workup", "treat", "escalate")
FALSE_ALARM_POINTS = {"workup": -3, "treat": -6, "escalate": -10}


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
    p_inf = sum(p for p, inf in zip(probs, infection) if inf) / (sum(probs) or 1)
    alarm = bool(infection) and infection[0] and action in ("workup", "treat", "escalate")
    return bool(names) and action in ACTIONS, alarm, p_inf, action


def points(label, hbo, alarm, action):
    """The points table (v2): catch >=6 h early +10, later +6, miss -10, recheck on septic -5, false alarms -3/-6/-10."""
    if label:
        if not alarm:
            return -5 if action == "recheck" else -10
        return 10 if (hbo or 0) >= 6 else 6
    return FALSE_ALARM_POINTS.get(action, -3) if alarm else 0


def _truth(answer):
    row = json.loads(answer)
    return int(row["label"]), row.get("hbo")


def points_score(completions, answer, **kwargs):
    """points/10 mapped from [-1, 1] to [0, 1]; an unparsable reply scores 0 (= -10 points)."""
    scores = []
    for completion, truth in zip(completions, answer, strict=True):
        ok, alarm, _, action = parse(completion_text(completion))
        label, hbo = _truth(truth)
        scores.append((points(label, hbo, alarm, action) / 10 + 1) / 2 if ok else 0.0)
    return scores


def brier_score(completions, answer, **kwargs):
    """1 - 4 (p - y)^2 mapped from [-3, 1] to [0, 1]; an unparsable reply scores as the original -1 did (0.5)."""
    scores = []
    for completion, truth in zip(completions, answer, strict=True):
        ok, _, p_inf, _ = parse(completion_text(completion))
        label, _ = _truth(truth)
        brier = 1.0 - 4.0 * (p_inf - label) ** 2 if ok else -1.0
        scores.append((brier + 3) / 4)
    return scores
