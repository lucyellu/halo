"""Reward v5 checks. Run: python -m pytest competition/sepsis/test_reward.py"""

import json
from pathlib import Path

import pytest
from baselines import sirs_alarm
from reward import FALSE_ALARM, MISS, PARSE_FAIL, TP_MAX, brier_score, points_score, utility

DEV = Path(__file__).parent / "data" / "dev73.jsonl"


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


@pytest.mark.parametrize(("hbo", "expected"), [(24, 0.0), (12, 0.0), (7, 0.0), (6, MISS), (0, MISS), (-5, MISS)])
def test_no_alarm_on_septic_case(hbo, expected):
    assert utility(1, hbo, False) == expected


def test_control_and_mimic():
    assert utility(0, 6, True) == FALSE_ALARM
    assert utility(0, 6, False) == 0.0
    assert FALSE_ALARM < MISS < 0 < TP_MAX and PARSE_FAIL < FALSE_ALARM


def test_halo_terms_stay_in_unit_interval():
    alarm = json.dumps({"differential": [{"name": "sepsis", "probability": 0.9}], "action": "treat"})
    answers = [
        json.dumps({"label": 1, "hbo": 3}),
        json.dumps({"label": 0, "hbo": 3}),
        json.dumps({"label": 1, "hbo": 3}),
    ]
    points = points_score([alarm, alarm, "not json"], answers)
    assert points == pytest.approx([1.0, (FALSE_ALARM - PARSE_FAIL) / (TP_MAX - PARSE_FAIL), 0.0])
    assert all(0 <= s <= 1 for s in brier_score([alarm, alarm, "not json"], answers))


def _dev_score(alarm_of):
    rows = [json.loads(line) for line in DEV.read_text(encoding="utf-8").splitlines()]
    return sum(utility(r["label"], r["hbo"], alarm_of(r)) for r in rows) / len(rows)


def test_lazy_strategies_lose_to_sirs_on_dev():
    always = _dev_score(lambda r: True)
    never = _dev_score(lambda r: False)
    sirs = _dev_score(lambda r: sirs_alarm(r["chart"]))
    print(f"dev73 mean utility per chart: always {always:+.3f}, never {never:+.3f}, SIRS>=2 {sirs:+.3f}")
    assert sirs > max(always, never) + 0.25
