"""Reward v6 checks. Run: python -m pytest competition/sepsis/test_reward.py"""

import json
import random
from pathlib import Path

import pytest
from baselines import sirs_alarm
from reward import (
    FALSE_ALARM,
    HOLD,
    MISS,
    PARSE_FAIL,
    TP_MAX,
    balanced_score,
    brier_score,
    class_weights,
    parse,
    points_score,
    utility,
)

DEV = Path(__file__).parent / "data" / "dev73.jsonl"
MIXES = (0.07, 0.25, 0.50)


@pytest.mark.parametrize(
    ("hbo", "expected"),
    [
        (24, FALSE_ALARM),
        (12.5, FALSE_ALARM),
        (12, 0.0),
        (9, TP_MAX / 2),
        (6, TP_MAX),
        (3, TP_MAX),
        (0, TP_MAX),
        (-1.5, TP_MAX / 2),
        (-3, 0.0),
        (-4, MISS),
    ],
)
def test_alarm_on_septic_case_by_hours_to_onset(hbo, expected):
    assert utility(1, hbo, True) == pytest.approx(expected)


@pytest.mark.parametrize(("hbo", "expected"), [(24, HOLD), (12, 0.0), (7, 0.0), (6, MISS), (0, MISS), (-5, MISS)])
def test_no_alarm_on_septic_case(hbo, expected):
    assert utility(1, hbo, False) == expected


def test_control_and_mimic():
    assert utility(0, 6, True) == FALSE_ALARM == -1.0
    assert utility(0, 6, False) == HOLD == 1.0
    assert MISS == PARSE_FAIL == -1.5


def test_class_weights_make_the_batch_mean_balanced():
    truths = [(1, 0)] + [(0, 0)] * 9
    weights = class_weights(truths)
    assert weights[0] == pytest.approx(5.0) and weights[1] == pytest.approx(0.5 * 10 / 9)
    scores = [TP_MAX] + [FALSE_ALARM] * 9
    assert balanced_score(truths, scores) == pytest.approx(0.5 * TP_MAX + 0.5 * FALSE_ALARM)
    assert class_weights([(0, 0)] * 3) == [1.0] * 3
    assert class_weights([(1, 24), (0, 0)]) == [1.0, 1.0]  # 24 h before onset counts as non-septic


def test_halo_term_is_weighted_by_the_batch_mix():
    alarm = json.dumps({"differential": [{"name": "sepsis", "probability": 0.9}], "action": "treat"})
    answers = [json.dumps({"label": 1, "hbo": 3})] + [json.dumps({"label": 0, "hbo": 3})] * 3
    points = points_score([alarm, alarm, "not json", alarm], answers)
    span = TP_MAX - PARSE_FAIL
    assert points == pytest.approx(
        [2.0, (FALSE_ALARM - PARSE_FAIL) / span * 2 / 3, 0.0, (FALSE_ALARM - PARSE_FAIL) / span * 2 / 3]
    )
    assert all(0 <= s <= 1 for s in brier_score([alarm, alarm, "not json", alarm], answers))


def _dev_rows():
    return [json.loads(line) for line in DEV.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mix(rows, share, seed=0):
    """All non-septic dev charts plus enough septic ones (seeded) for the given septic share."""
    septic = [r for r in rows if r["label"]]
    controls = [r for r in rows if not r["label"]]
    n_pos = max(1, round(share * len(controls) / (1 - share)))
    return random.Random(seed).sample(septic, n_pos) + controls


def dev_scores(share):
    rows = _mix(_dev_rows(), share)
    truths = [(r["label"], r["hbo"]) for r in rows]

    def score(alarm_of):
        return balanced_score(truths, [utility(r["label"], r["hbo"], alarm_of(r)) for r in rows])

    return {
        "always": score(lambda r: True),
        "never": score(lambda r: False),
        "sirs": score(lambda r: sirs_alarm(r["chart"])),
    }


@pytest.mark.parametrize("share", MIXES)
def test_lazy_strategies_lose_to_sirs_at_every_mix(share):
    s = dev_scores(share)
    print(f"dev73 at {share:.0%} septic: always {s['always']:+.3f}, never {s['never']:+.3f}, SIRS>=2 {s['sirs']:+.3f}")
    assert s["always"] == pytest.approx(0.0)
    assert s["never"] == pytest.approx(-0.25)
    assert s["sirs"] > 0


def test_plain_decision_format():
    assert parse('{"decision": "alarm", "reason": "HR 120"}')[:2] == (True, True)
    assert parse('{"decision": "Hold", "reason": "normal"}')[:2] == (True, False)
    assert parse('{"decision": "maybe"}')[0] is False
