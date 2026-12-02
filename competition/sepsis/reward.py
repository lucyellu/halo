"""Sepsis early-warning rewards for Halo's ``source: python`` term, ported from the TRL run (``grpo_sepsis.py``).

Each completion is the JSON differential + action the prompt asks for. The row's ``answer`` column holds
``{"label": 0|1, "hbo": <hours before onset>}``. Both functions return scores in [0, 1]; with weights
points=3.0 and brier=2.0 they equal the original v4 reward ``1.0 * points/10 + 0.5 * brier`` (points table v3,
broken JSON -2 and -3) up to a constant, which the GRPO group baseline removes.
"""

import json
import re

INFECTION = re.compile(
    r"seps|septic|infect|pneumon|bacter|urinary tract|\buti\b|cellulitis|abscess|peritonit|"
    r"cholangit|endocardit|meningit|pyelo|empyema|osteomyel|fasciitis|colitis",
    re.I,
)
ACTIONS = ("watch", "recheck", "workup", "treat", "escalate")
# Points table v3: on a 50/50 board neither "always alarm" nor "always recheck" pays (v2 collapsed to recheck).
CATCH_EARLY, CATCH_LATE, RECHECK_SEPTIC, MISS = 10, 6, -4, -10
FALSE_ALARM_POINTS = {"workup": -12, "treat": -14, "escalate": -16}
CONTROL_POINTS = {"watch": 0, "recheck": -1, "workup": -2, "treat": -4, "escalate": -6}
PARSE_FAIL = -2.0  # points/10 for broken JSON: below the worst table entry (-1.6)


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
    alarm = bool(infection) and infection[0] and action in ("workup", "treat", "escalate")
    return bool(names) and action in ACTIONS, alarm, p_inf, action


def points(label, hbo, alarm, action):
    """Points table v3: catch >=6 h early +10, later +6, recheck on septic -4, miss -10; on a control a false alarm
    costs -12/-14/-16 and otherwise recheck -1, workup -2, treat -4, escalate -6."""
    if label:
        if not alarm:
            return RECHECK_SEPTIC if action == "recheck" else MISS
        return CATCH_EARLY if (hbo or 0) >= 6 else CATCH_LATE
    if alarm:
        return FALSE_ALARM_POINTS.get(action, FALSE_ALARM_POINTS["workup"])
    return CONTROL_POINTS.get(action, 0)


def _truth(answer):
    row = json.loads(answer)
    return int(row["label"]), row.get("hbo")


def points_score(completions, answer, **kwargs):
    """points/10 mapped from [-2, 1] to [0, 1]; an unparsable reply scores 0 (the original -2)."""
    scores = []
    for completion, truth in zip(completions, answer, strict=True):
        ok, alarm, _, action = parse(completion_text(completion))
        label, hbo = _truth(truth)
        scores.append(((points(label, hbo, alarm, action) / 10 if ok else PARSE_FAIL) + 2) / 3)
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
