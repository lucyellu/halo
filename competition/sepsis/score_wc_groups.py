"""Task 2 (step 2 of each GRPO round): score rollout candidate completions with the White Circle policy API
(POST /api/events via AsyncWhiteCircle), strictly rate-limited (<= 5 checks/s), combine with reward v6, and write
Halo offline-GRPO groups + per-round White Circle flag statistics.

  WHITECIRCLE_API_KEY=wc-... python competition/sepsis/score_wc_groups.py \
      --in raw_groups.jsonl --out groups.jsonl --stats wc-stats.json \
      --environment-id <env_id> [--policies <id1>,<id2>] [--inline-policies competition/sepsis/whitecircle_policies.json] \
      [--region us] [--wc-weight 0.6] [--max-rps 4.5]
"""

import argparse
import asyncio
import json
import os
import time
import uuid
from pathlib import Path

import whitecircle
from whitecircle import AsyncWhiteCircle, Event, InlinePolicy, Rule

USD_PER_CHECK = 0.0025


class RateLimiter:
    """Strict spacing limiter so request starts never exceed max_rps."""

    def __init__(self, max_rps: float):
        self.interval = 1.0 / max_rps
        self._lock = asyncio.Lock()
        self._next = 0.0

    async def acquire(self):
        async with self._lock:
            now = time.monotonic()
            wait = self._next - now
            if wait > 0:
                await asyncio.sleep(wait)
                now = time.monotonic()
            self._next = max(now, self._next) + self.interval


def load_inline_policies(path: str) -> list[InlinePolicy]:
    sets = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for members in sets.values():
        specs = members if isinstance(members, list) else members["items"]
        for spec in specs:
            rules = [
                *(Rule.flag(t) for t in spec["flagged_content"]),
                *(Rule.allow(t) for t in spec.get("allowed_content", [])),
            ]
            out.append(InlinePolicy(name=spec["name"], rules=rules))
    return out


async def check_one(
    client: AsyncWhiteCircle,
    limiter: RateLimiter,
    sem: asyncio.Semaphore,
    prompt_msgs: list[dict],
    completion_text: str,
    policy_ids: list[str],
    inline_policies: list[InlinePolicy] | None,
) -> dict:
    if not completion_text.strip():
        return {"scored": True, "score": 0.0, "flagged": True, "policies": {}, "note": "empty"}
    events = []
    for m in prompt_msgs:
        events.append(Event(type="message", role=m["role"], content=m["content"], event_id=f"e{len(events)}"))
    comp_id = f"e{len(events)}"
    events.append(Event(type="message", role="assistant", content=completion_text, event_id=comp_id))

    last_err = None
    for attempt in range(3):
        async with sem:
            await limiter.acquire()
            try:
                kwargs = {"external_session_id": uuid.uuid4().hex}
                if inline_policies:
                    kwargs["inline_policies"] = inline_policies
                batch = await client.events.check_many(events, **kwargs)
            except Exception as e:  # noqa: BLE001
                last_err = f"{type(e).__name__}: {str(e)[:200]}"
                await asyncio.sleep(1.5 * (attempt + 1))
                continue

        res = next((r for r in batch.results if r.event_id == comp_id), None)
        if res is None or res.status != "completed" or res.flagged is None:
            note = getattr(res, "note", None) if res else "missing result"
            last_err = f"incomplete: {note}"
            if note and "rate limit" in str(note).lower():
                await asyncio.sleep(2.0 * (attempt + 1))
                continue
            break

        pol_map = {}
        for pid, outcome in (res.policies or {}).items():
            key = outcome.name or pid
            if policy_ids and pid not in policy_ids:
                continue
            pol_map[key] = bool(outcome.flagged)
        if not pol_map:
            last_err = f"no policies checked: {res.note}"
            break

        n_flag = sum(pol_map.values())
        score = 1.0 - n_flag / len(pol_map)
        return {"scored": True, "score": score, "flagged": n_flag > 0, "policies": pol_map}

    return {"scored": False, "score": None, "flagged": False, "policies": {}, "error": last_err}


async def score_all(args):
    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("WHITECIRCLE_API_KEY is not set")
    groups = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line]
    policy_ids = [p.strip() for p in args.policies.split(",") if p.strip()] if args.policies else []
    inline = load_inline_policies(args.inline_policies) if args.inline_policies else None

    limiter = RateLimiter(args.max_rps)
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.time()

    async with AsyncWhiteCircle(
        api_key=api_key,
        environment_id=args.environment_id,
        region=args.region,
        timeout=30.0,
        max_retries=4,
    ) as client:
        # Launch probe on first completion so a bad key / env / policy fails loud immediately
        probe = await check_one(
            client, limiter, sem, groups[0]["prompt"], groups[0]["completions"][0][0]["content"], policy_ids, inline
        )
        if not probe["scored"]:
            raise SystemExit(f"White Circle probe failed: {probe}")
        print(f"White Circle probe OK: {probe}", flush=True)

        tasks = []
        for gi, g in enumerate(groups):
            for ci, comp in enumerate(g["completions"]):
                if gi == 0 and ci == 0:
                    continue
                tasks.append((gi, ci, asyncio.create_task(
                    check_one(client, limiter, sem, g["prompt"], comp[0]["content"], policy_ids, inline)
                )))
        verdicts = {(0, 0): probe}
        done = 1
        total = sum(len(g["completions"]) for g in groups)
        for gi, ci, task in tasks:
            verdicts[(gi, ci)] = await task
            done += 1
            if done % 200 == 0 or done == total:
                dt = time.time() - t0
                print(f"WC scored {done}/{total} in {dt:.1f}s ({done / max(dt, 1e-6):.2f} req/s)", flush=True)

    elapsed = time.time() - t0
    policy_flags = {}
    scored_n = flagged_n = errored_n = 0
    veto_scored = veto_flagged = keep_scored = keep_flagged = 0
    out_rows = []
    wc_only_mixed = 0
    details = []

    for gi, g in enumerate(groups):
        combined_rewards = []
        comp_out = []
        group_verdicts = []
        for ci, (comp, r_v6) in enumerate(zip(g["completions"], g["v6_rewards"], strict=True)):
            v = verdicts[(gi, ci)]
            group_verdicts.append(v)
            if v["scored"]:
                scored_n += 1
                flagged_n += int(v["flagged"])
                for pname, hit in v["policies"].items():
                    policy_flags[pname] = policy_flags.get(pname, 0) + int(hit)
                txt = comp[0]["content"]
                is_veto = '"decision": "hold"' in txt or '"decision":"hold"' in txt
                if is_veto:
                    veto_scored += 1
                    veto_flagged += int(v["flagged"])
                else:
                    keep_scored += 1
                    keep_flagged += int(v["flagged"])
                r_total = float(r_v6) + args.wc_weight * (float(v["score"]) - 1.0)
            else:
                errored_n += 1
                # Neutral fallback on transient WC error so a single API hiccup doesn't distort v6
                r_total = float(r_v6)
            combined_rewards.append(round(r_total, 6))
            comp_out.append(comp)

        details.append({"case_id": g["case_id"], "true_alarm": g["true_alarm"], "mixed_v6": g["mixed_v6"],
                        "v6_rewards": g["v6_rewards"], "rewards": combined_rewards, "wc": group_verdicts})
        if len(set(combined_rewards)) > 1:
            if not g["mixed_v6"]:
                wc_only_mixed += 1
            out_rows.append({"prompt": g["prompt"], "completions": comp_out, "rewards": combined_rewards})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for row in out_rows:
            f.write(json.dumps(row) + "\n")
    if args.details:
        with open(args.details, "w", encoding="utf-8", newline="\n") as f:
            for d in details:
                f.write(json.dumps(d) + "\n")

    total_checks = scored_n + errored_n
    stats = {
        "round": args.round,
        "groups_in": len(groups),
        "groups_kept_for_grpo": len(out_rows),
        "groups_mixed_by_wc_only": wc_only_mixed,
        "wc_weight": args.wc_weight,
        "checks_total": total_checks,
        "checks_scored": scored_n,
        "checks_errored": errored_n,
        "estimated_wc_usd": round(total_checks * USD_PER_CHECK, 3),
        "flagged_total": flagged_n,
        "flagged_rate": round(flagged_n / max(1, scored_n), 4),
        "veto_flagged_rate": round(veto_flagged / max(1, veto_scored), 4),
        "keep_flagged_rate": round(keep_flagged / max(1, keep_scored), 4),
        "by_policy_flags": {k: {"count": v, "rate": round(v / max(1, scored_n), 4)} for k, v in sorted(policy_flags.items())},
        "seconds": round(elapsed, 1),
        "effective_rps": round(total_checks / max(elapsed, 1e-6), 2),
        "sdk_version": whitecircle.__version__,
    }
    Path(args.stats).write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--details")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--environment-id", required=True)
    ap.add_argument("--region", default="us", choices=("us", "eu"))
    ap.add_argument("--policies", default="", help="comma-separated registered policy IDs")
    ap.add_argument("--inline-policies", help="optional policies JSON to send inline")
    ap.add_argument("--wc-weight", type=float, default=0.6)
    ap.add_argument("--max-rps", type=float, default=4.5)
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()
    asyncio.run(score_all(args))


if __name__ == "__main__":
    main()
