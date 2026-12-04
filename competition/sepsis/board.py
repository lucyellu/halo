"""Board metrics for one set of scored charts under reward v6: score, sensitivity, false-alarm rate, parse rate."""

from reward import PARSE_FAIL, balanced_score, is_septic, utility


def summarize(records):
    """records: dicts with label, hbo, ok, alarm and optionally tokens. -> metrics dict (rounded)."""
    truths = [(r["label"], r["hbo"]) for r in records]
    scores = [utility(r["label"], r["hbo"], r["alarm"]) if r["ok"] else PARSE_FAIL for r in records]
    septic = [r for r, t in zip(records, truths, strict=True) if is_septic(*t)]
    other = [r for r, t in zip(records, truths, strict=True) if not is_septic(*t)]
    out = {
        "n": len(records),
        "n_septic": len(septic),
        "score_v6": balanced_score(truths, scores),
        "sensitivity": sum(r["ok"] and r["alarm"] for r in septic) / max(1, len(septic)),
        "false_alarm_rate": sum(r["ok"] and r["alarm"] for r in other) / max(1, len(other)),
        "parse_rate": sum(r["ok"] for r in records) / max(1, len(records)),
    }
    if all("tokens" in r for r in records) and records:
        out["tokens_per_answer"] = sum(r["tokens"] for r in records) / len(records)
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


def by_set_and_mix(records):
    """{"A-test/natural": metrics, ...} for every (set, mix) present; records carry set and mix (a list)."""
    groups = {}
    for r in records:
        for mix in r["mix"]:
            groups.setdefault(f"{r['set']}/{mix}", []).append(r)
    return {key: summarize(rows) for key, rows in sorted(groups.items())}
