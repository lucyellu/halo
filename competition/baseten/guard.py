"""Hard spend cap for the Baseten sepsis-veto deployment.

Baseten's monthly budget only emails for dedicated deployments; it never stops them
(docs.baseten.co/organization/billing#budget-enforcement). This script is the cap:
it tallies billable minutes itself every 60 s, cross-checks Baseten's own usage API,
and deactivates the deployment once spend reaches the cap.

    set BASETEN_API_KEY=...            (never commit it)
    python competition/baseten/guard.py setup  --model-id M --deployment-id D
    python competition/baseten/guard.py watch  --model-id M --deployment-id D --cap 5
    python competition/baseten/guard.py status --model-id M --deployment-id D

Leave `watch` running for as long as the deployment is active. If it stops, the cap
stops with it; the deployment itself still scales to zero after `scale_down_delay`.
Re-enable after a trip with:  POST /v1/models/M/deployments/D/activate  (or the dashboard).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

API = "https://api.baseten.co/v1"
# Per-minute list prices (dedicated). Slightly rounded up so the tally errs high.
RATE_PER_MIN = {"H100": 0.1084, "A100": 0.0667}
# Statuses where no replica is metered. Everything else (BUILDING, DEPLOYING, WAKING_UP,
# ACTIVE, UPDATING, ...) is counted as billable, which over-counts rather than under-counts.
IDLE = {"SCALED_TO_ZERO", "INACTIVE", "FAILED", "BUILD_FAILED", "DEPLOY_FAILED", "BUILD_STOPPED"}
STATE = Path(__file__).with_name(".guard_state.json")  # git-ignored via competition/baseten/.gitignore


def call(method: str, path: str, body: dict | None = None) -> dict:
    key = os.environ.get("BASETEN_API_KEY")
    if not key:
        sys.exit("BASETEN_API_KEY is not set")
    req = urllib.request.Request(
        API + path,
        method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read() or b"{}")


def dep_path(a: argparse.Namespace) -> str:
    return f"/models/{a.model_id}/deployments/{a.deployment_id}"


def replicas(dep: dict) -> int:
    status = str(dep.get("status", "")).upper()
    if status in IDLE:
        return 0
    n = dep.get("active_replica_count")
    return max(1, int(n)) if isinstance(n, (int, float)) else 1


def baseten_reported(a: argparse.Namespace) -> float | None:
    """Baseten's own figure for this deployment this month (lags up to ~1 h). None if unavailable."""
    now = datetime.now(timezone.utc)
    start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    q = f"/billing/usage_summary?start_date={start:%Y-%m-%dT%H:%M:%SZ}&end_date={now:%Y-%m-%dT%H:%M:%SZ}"
    try:
        rows = call("GET", q).get("dedicated_usage", {}).get("breakdown", [])
    except (urllib.error.URLError, ValueError):
        return None
    total = 0.0
    for row in rows:
        if row.get("billable_resource", {}).get("id") == a.deployment_id:
            total += float(row.get("subtotal") or 0) + float(row.get("credits_used") or 0)
    return total


def load_state(a: argparse.Namespace) -> dict:
    if STATE.exists():
        s = json.loads(STATE.read_text())
        if s.get("deployment_id") == a.deployment_id:
            return s
    return {"deployment_id": a.deployment_id, "tally": 0.0, "tripped": False}


def cmd_setup(a: argparse.Namespace) -> None:
    settings = {
        "min_replica": 0,  # scale to zero when idle: $0 while nobody is using it
        "max_replica": 1,  # never more than one GPU, whatever the traffic
        "scale_down_delay": a.scale_down_delay,
        "autoscaling_window": 60,
        "concurrency_target": 16,
    }
    print(call("PATCH", dep_path(a) + "/autoscaling_settings", settings))
    print("requested:", settings)


def cmd_status(a: argparse.Namespace) -> None:
    dep = call("GET", dep_path(a))
    s = load_state(a)
    print(json.dumps({
        "status": dep.get("status"),
        "replicas": replicas(dep),
        "autoscaling": dep.get("autoscaling_settings"),
        "guard_tally_usd": round(s["tally"], 2),
        "baseten_reported_usd": baseten_reported(a),
        "tripped": s["tripped"],
    }, indent=2))


def cmd_watch(a: argparse.Namespace) -> None:
    rate = RATE_PER_MIN[a.gpu]
    # Stop one poll interval early so the minute in flight cannot push spend past the cap.
    trip_at = a.cap - rate * (a.interval / 60) * 1.5
    s = load_state(a)
    last = time.monotonic()
    last_reported_check = 0.0
    print(f"guard: cap ${a.cap:.2f}, {a.gpu} ${rate * 60:.2f}/h, trips at ${trip_at:.2f}, tally so far ${s['tally']:.2f}")
    while True:
        try:
            dep = call("GET", dep_path(a))
        except (urllib.error.URLError, ValueError) as e:
            # Can't see the deployment: assume it is billing, so the tally keeps rising.
            print(f"{datetime.now():%H:%M:%S} poll failed ({e}); counting as billable")
            dep = {"status": "UNKNOWN"}
        now = time.monotonic()
        n = replicas(dep)
        s["tally"] += n * rate * (now - last) / 60
        last = now
        spent = s["tally"]
        if time.time() - last_reported_check > 900:
            reported = baseten_reported(a)
            last_reported_check = time.time()
            if reported is not None and reported > spent:
                s["tally"] = spent = reported
        STATE.write_text(json.dumps(s))
        print(f"{datetime.now():%H:%M:%S} {dep.get('status')} replicas={n} spent~${spent:.2f}/{a.cap:.2f}")
        if spent >= trip_at and not s["tripped"]:
            print("CAP REACHED: deactivating deployment")
            try:
                call("PATCH", dep_path(a) + "/autoscaling_settings", {"min_replica": 0})
            finally:
                print(call("POST", dep_path(a) + "/deactivate"))
            s["tripped"] = True
            STATE.write_text(json.dumps(s))
            return
        time.sleep(a.interval)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["setup", "watch", "status"])
    p.add_argument("--model-id", required=True)
    p.add_argument("--deployment-id", required=True)
    p.add_argument("--cap", type=float, default=5.0, help="USD; deployment is deactivated at this spend")
    p.add_argument("--gpu", choices=sorted(RATE_PER_MIN), default="H100")
    p.add_argument("--interval", type=int, default=60, help="poll seconds")
    p.add_argument("--scale-down-delay", type=int, default=120, help="idle seconds before scaling to zero")
    a = p.parse_args()
    {"setup": cmd_setup, "watch": cmd_watch, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
