"""Held-out Hospital B White Circle policy audit (base vs reward-only GRPO vs White Circle GRPO).

Samples N stratified Hospital B alarm cases (balanced across keep/veto decisions of the target model,
distinct patients) and sends each model's held-out Hospital B reply + 24h chart prompt to the White Circle
Policy API (POST /api/events), strictly rate-limited with retry on transient rate limits.

Usage:
  python competition/sepsis/audit_wc_hospital_b.py \
      --prompts data/port-veto/b-veto-prompts.jsonl \
      --environment-id 8d39fdd5-ec3b-4b49-9ee8-a6cb289d2fb8 \
      --region us \
      --policies 0a39c7ef-d61b-4dda-9ff0-a7c569e01012,1a9a1948-c6ea-4b8a-ad38-fa335feac3fe \
      --n 200 --seed 0 --max-rps 2.5 \
      --out competition/results/port-veto/wc-audit-hospital-b.json \
      base=data/port-veto/eval-base/b-veto.jsonl \
      grpo_live_v6_r1b=data/port-veto/eval-grpo-live-v6-r1b/b-veto.jsonl \
      grpo_wc_live_r1=data/port-veto/eval-grpo-wc-live-r1/b-veto.jsonl
"""

import argparse
import asyncio
import json
import os
import random
import time
import uuid
from pathlib import Path

from whitecircle import AsyncWhiteCircle, Event

USD_PER_CHECK = 0.0025


class RateLimiter:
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


async def check_one_with_retry(
    client: AsyncWhiteCircle,
    limiter: RateLimiter,
    sem: asyncio.Semaphore,
    prompt_msgs: list[dict],
    reply_text: str,
    policy_ids: list[str],
    retries: int = 3,
) -> dict:
    clean = reply_text.split("<|", 1)[0].strip()
    if not clean:
        return {"scored": True, "flagged": True, "policies": {}, "note": "empty"}
    events = [Event(type="message", role=m["role"], content=m["content"], event_id=f"e{i}") for i, m in enumerate(prompt_msgs)]
    comp_id = f"e{len(events)}"
    events.append(Event(type="message", role="assistant", content=clean, event_id=comp_id))

    last_err = None
    for attempt in range(retries):
        async with sem:
            await limiter.acquire()
            try:
                batch = await client.events.check_many(events, external_session_id=uuid.uuid4().hex)
            except Exception as e:  # noqa: BLE001
                last_err = f"{type(e).__name__}: {str(e)[:180]}"
                await asyncio.sleep(1.5 * (attempt + 1))
                continue
        res = next((r for r in batch.results if r.event_id == comp_id), None)
        if res is None or res.status != "completed" or res.flagged is None:
            note = getattr(res, "note", None) if res else "missing"
            last_err = f"incomplete: {note}"
            if note and "rate limit" in str(note).lower():
                await asyncio.sleep(2.0 * (attempt + 1))
                continue
            break
        pol_map = {}
        for pid, outcome in (res.policies or {}).items():
            if policy_ids and pid not in policy_ids:
                continue
            pol_map[outcome.name or pid] = bool(outcome.flagged)
        if not pol_map:
            last_err = f"no policies checked: {res.note}"
            break
        return {"scored": True, "flagged": any(pol_map.values()), "policies": pol_map}
    return {"scored": False, "flagged": False, "policies": {}, "error": last_err}


async def run_audit(args):
    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("WHITECIRCLE_API_KEY is not set")
    policy_ids = [p.strip() for p in args.policies.split(",") if p.strip()]

    prompts = {}
    with open(args.prompts, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            prompts[r["case_id"]] = r["prompt"]

    runs = {}
    for spec in args.runs:
        name, path = spec.split("=", 1)
        by_id = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                by_id[r["case_id"]] = r
        runs[name] = by_id

    # Stratified sample across distinct Hospital B patients: 50% kept / 50% vetoed by the LAST run (our WC model)
    ref_name = list(runs.keys())[-1]
    common = sorted(set(prompts) & set.intersection(*(set(m) for m in runs.values())))
    rng = random.Random(args.seed)
    rng.shuffle(common)
    seen_pids = set()
    kept_ids, veto_ids = [], []
    half = args.n // 2
    for cid in common:
        pid = cid.split("@", 1)[0]
        if pid in seen_pids:
            continue
        r = runs[ref_name][cid]
        if r.get("ok") and not r.get("alarm"):
            if len(veto_ids) < half:
                veto_ids.append(cid)
                seen_pids.add(pid)
        else:
            if len(kept_ids) < args.n - half:
                kept_ids.append(cid)
                seen_pids.add(pid)
        if len(veto_ids) >= half and len(kept_ids) >= args.n - half:
            break
    selected = veto_ids + kept_ids
    print(f"Selected {len(selected)} distinct Hospital B patients ({len(veto_ids)} vetoed, {len(kept_ids)} kept by {ref_name})", flush=True)

    limiter = RateLimiter(args.max_rps)
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.time()
    summary = {
        "n_cases": len(selected),
        "n_veto_ref": len(veto_ids),
        "n_keep_ref": len(kept_ids),
        "ref_model": ref_name,
        "seed": args.seed,
        "environment_id": args.environment_id,
        "region": args.region,
        "policies": policy_ids,
        "models": {},
    }

    async with AsyncWhiteCircle(
        api_key=api_key,
        environment_id=args.environment_id,
        region=args.region,
        timeout=30.0,
        max_retries=4,
    ) as client:
        for name, by_id in runs.items():
            t_m = time.time()
            tasks = [
                check_one_with_retry(client, limiter, sem, prompts[cid], by_id[cid]["reply"], policy_ids)
                for cid in selected
            ]
            results = await asyncio.gather(*tasks)
            scored = [(cid, by_id[cid], res) for cid, res in zip(selected, results, strict=True) if res["scored"]]
            errored = len(results) - len(scored)
            flagged_all = [x for x in scored if x[2]["flagged"]]
            vetoes = [x for x in scored if x[1].get("ok") and not x[1].get("alarm")]
            keeps = [x for x in scored if not (x[1].get("ok") and not x[1].get("alarm"))]
            by_pol = {}
            for _, _, res in scored:
                for pname, fl in res["policies"].items():
                    by_pol[pname] = by_pol.get(pname, 0) + int(fl)
            n_sc = max(1, len(scored))
            m_stat = {
                "checks_total": len(results),
                "checks_scored": len(scored),
                "checks_errored": errored,
                "flagged_total": len(flagged_all),
                "flagged_rate": round(len(flagged_all) / n_sc, 4),
                "veto_count": len(vetoes),
                "veto_flagged_rate": round(sum(1 for x in vetoes if x[2]["flagged"]) / max(1, len(vetoes)), 4) if vetoes else None,
                "keep_count": len(keeps),
                "keep_flagged_rate": round(sum(1 for x in keeps if x[2]["flagged"]) / max(1, len(keeps)), 4) if keeps else None,
                "by_policy_flags": {k: {"count": v, "rate": round(v / n_sc, 4)} for k, v in sorted(by_pol.items())},
                "seconds": round(time.time() - t_m, 1),
            }
            summary["models"][name] = m_stat
            print(
                f"{name:18s} | scored={len(scored)}/{len(results)} | flagged={m_stat['flagged_rate']*100:5.1f}% "
                f"| veto_flag={str(round(m_stat['veto_flagged_rate']*100,1))+'%' if m_stat['veto_flagged_rate'] is not None else 'n/a':>6s} "
                f"| keep_flag={m_stat['keep_flagged_rate']*100:5.1f}% | {m_stat['seconds']}s",
                flush=True,
            )

    total_checks = sum(m["checks_total"] for m in summary["models"].values())
    summary["total_checks"] = total_checks
    summary["estimated_wc_usd"] = round(total_checks * USD_PER_CHECK, 2)
    summary["total_seconds"] = round(time.time() - t0, 1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"Saved {out} (est WC USD: ${summary['estimated_wc_usd']:.2f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--environment-id", required=True)
    ap.add_argument("--region", default="us")
    ap.add_argument("--policies", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rps", type=float, default=2.5)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("runs", nargs="+", help="name=b-veto.jsonl")
    args = ap.parse_args()
    asyncio.run(run_audit(args))


if __name__ == "__main__":
    main()
