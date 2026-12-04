"""Rule baselines that read a rendered chart (the text the model sees) and decide whether to alarm.

SIRS (Bone et al., 1992): alarm when at least two of temperature > 38 or < 36 C, heart rate > 90, respiratory rate
> 20 or PaCO2 < 32 mmHg, white cells > 12 or < 4 K/uL hold on the latest value of each in the chart. qSOFA needs
the Glasgow Coma Scale, which the 2019 challenge data does not have.
"""

import re

LINE = re.compile(r"^[+-]\d+:\d+\s+(?:VITAL|LAB)\s+(.+?)\s+(-?\d+(?:\.\d+)?)", re.M)


def latest(chart):
    """-> {measurement name: last value in the chart}."""
    values = {}
    for name, value in LINE.findall(chart):
        values[name] = float(value)
    return values


def sirs_count(chart):
    v = latest(chart)
    criteria = [
        "Temp C" in v and (v["Temp C"] > 38 or v["Temp C"] < 36),
        "HR" in v and v["HR"] > 90,
        ("RR" in v and v["RR"] > 20) or ("pCO2" in v and v["pCO2"] < 32),
        "White blood cells" in v and (v["White blood cells"] > 12 or v["White blood cells"] < 4),
    ]
    return sum(criteria)


def sirs_alarm(chart, threshold=2):
    return sirs_count(chart) >= threshold
