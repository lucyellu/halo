"""Scrub secrets and PII from Halo Competition agent session trajectories and package trajectories.tar.gz.

Collects ONLY the Claude Code and Antigravity session logs used for this White Circle Halo Competition
submission, redacts every secret value from local .env / assets/keys / ~/.modal.toml / ~/.cache/huggingface
plus regex patterns for API keys, tokens, PEM blocks, personal emails, and local Windows username paths,
runs a strict post-scrub zero-hit verification scan, and writes trajectories.tar.gz.

Usage:
  python competition/sepsis/package_trajectories.py --out logs/trajectories.tar.gz
"""

import argparse
import json
import os
import re
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = REPO_ROOT.parent
USER_HOME = Path(os.environ.get("USERPROFILE") or Path.home())

CLAUDE_DIR = USER_HOME / ".claude" / "projects" / "L--Projects-white-circle"
ANTIGRAVITY_BRAIN = USER_HOME / ".gemini" / "antigravity" / "brain"

# Only sessions directly used for this White Circle Halo Competition submission
ANTIGRAVITY_SESSIONS = [
    ("09e5c708-e14d-48a1-96a2-60719426f9d3", "antigravity_01_sepsis_burden_explorer"),
    ("1a9f4405-a443-4e20-855d-625213973b18", "antigravity_02_main_training_eval_submission"),
    ("4c6d93dc-65c8-4b9d-9f83-91839a02ea78", "antigravity_02b_browser_faq_activity_check"),
    ("39522761-e05d-41ca-b991-cfda9c42560b", "antigravity_03_presentation_deck"),
    ("3417801e-04d9-4920-ab81-686226f957fd", "antigravity_04_independent_judge_review"),
]

# Regex rules applied to every line (order matters: PEM blocks and specific prefixes first)
REGEX_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("pem_private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"), "[REDACTED_PRIVATE_KEY]"),
    ("hf_token", re.compile(r"hf_[A-Za-z0-9]{12,}"), "[REDACTED_HF_TOKEN]"),
    ("wc_key", re.compile(r"(?<![A-Za-z0-9_-])wc-[A-Za-z0-9_-]{14,}"), "[REDACTED_WC_KEY]"),
    ("sk_key", re.compile(r"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{16,}"), "[REDACTED_API_KEY]"),
    ("modal_key", re.compile(r"(?<![A-Za-z0-9_-])(?:ak|as)-[A-Za-z0-9]{14,}"), "[REDACTED_MODAL_TOKEN]"),
    ("gh_token", re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"), "[REDACTED_GH_TOKEN]"),
    ("aws_key", re.compile(r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}"), "[REDACTED_AWS_KEY]"),
    ("google_key", re.compile(r"AIza[0-9A-Za-z_-]{20,}"), "[REDACTED_GOOGLE_KEY]"),
    ("bearer_hdr", re.compile(r"(?i)(Authorization[\"']?\s*[:=]\s*[\"']?Bearer\s+)[A-Za-z0-9._~+/=-]{12,}"), r"\1[REDACTED_BEARER]"),
    ("env_secret_assign", re.compile(r"(?i)\b([A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD|PASSWD)[A-Z0-9_]*\s*[=:]\s*[\"']?)[A-Za-z0-9._~+/=-]{12,}"), r"\1[REDACTED_SECRET]"),
    ("personal_email", re.compile(r"\b[A-Za-z0-9._%+-]+@(?:gmail|icloud|yahoo|hotmail|outlook|live|me|protonmail|proton)\.[A-Za-z]{2,}\b", re.I), "[REDACTED_EMAIL]"),
    ("win_home_bs", re.compile(r"(?i)C:\\\\?Users\\\\?lucyl\b"), r"C:\\Users\\<USER>"),
    ("win_home_fs", re.compile(r"(?i)C:/Users/lucyl\b"), "C:/Users/<USER>"),
]

# Post-scrub verification patterns (must return 0 hits across all staged files!)
VERIFY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("hf_token", re.compile(r"hf_[A-Za-z0-9]{12,}")),
    ("wc_key", re.compile(r"(?<![A-Za-z0-9_-])wc-[A-Za-z0-9_-]{14,}")),
    ("sk_key", re.compile(r"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{16,}")),
    ("modal_key", re.compile(r"(?<![A-Za-z0-9_-])(?:ak|as)-[A-Za-z0-9]{14,}")),
    ("gh_token", re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})")),
    ("aws_key", re.compile(r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}")),
    ("google_key", re.compile(r"AIza[0-9A-Za-z_-]{20,}")),
    ("pem_key", re.compile(r"BEGIN [A-Z0-9 ]*PRIVATE KEY")),
    ("personal_email", re.compile(r"[A-Za-z0-9._%+-]+@(?:gmail|icloud|yahoo|hotmail|outlook|live|me|protonmail|proton)\.[A-Za-z]{2,}", re.I)),
]


def load_exact_secrets() -> list[str]:
    """Load exact secret strings from local key stores in memory only (never printed or written)."""
    secrets: set[str] = set()

    # 1. halo-private/.env values
    env_p = REPO_ROOT / ".env"
    if env_p.exists():
        for line in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            v = v.strip().strip('"').strip("'")
            if len(v) >= 8 and any(w in k.upper() for w in ("KEY", "TOKEN", "SECRET", "PASS", "AUTH")):
                secrets.add(v)

    # 2. workspace/assets/keys/*
    keys_dir = WORKSPACE_ROOT / "assets" / "keys"
    if keys_dir.exists():
        for p in keys_dir.iterdir():
            if p.is_file() and p.stat().st_size < 65536:
                for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    v = line.strip().strip('"').strip("'")
                    if len(v) >= 8:
                        secrets.add(v)

    # 3. ~/.modal.toml tokens
    modal_toml = USER_HOME / ".modal.toml"
    if modal_toml.exists():
        for m in re.finditer(r'token_(?:id|secret)\s*=\s*"([^"]{8,})"', modal_toml.read_text(encoding="utf-8", errors="ignore")):
            secrets.add(m.group(1))

    # 4. ~/.cache/huggingface/token
    hf_tok = USER_HOME / ".cache" / "huggingface" / "token"
    if hf_tok.exists():
        v = hf_tok.read_text(encoding="utf-8", errors="ignore").strip()
        if len(v) >= 8:
            secrets.add(v)

    # Sort longest first so partial substrings don't shadow full secrets
    return sorted(secrets, key=len, reverse=True)


def scrub_text(text: str, exact_secrets: list[str], counts: dict[str, int]) -> str:
    for s in exact_secrets:
        if s in text:
            n = text.count(s)
            counts["exact_secret"] = counts.get("exact_secret", 0) + n
            text = text.replace(s, "[REDACTED_SECRET]")
    for name, pat, repl in REGEX_RULES:
        text, n = pat.subn(repl, text)
        if n:
            counts[name] = counts.get(name, 0) + n
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-dir", default="logs/trajectories_staged")
    ap.add_argument("--out", default="logs/trajectories.tar.gz")
    args = ap.parse_args()

    stage_dir = REPO_ROOT / args.stage_dir
    out_tar = REPO_ROOT / args.out
    if stage_dir.exists():
        for p in sorted(stage_dir.rglob("*"), reverse=True):
            if p.is_file():
                p.unlink()
            elif p.is_dir():
                p.rmdir()
    stage_dir.mkdir(parents=True, exist_ok=True)

    exact_secrets = load_exact_secrets()
    counts: dict[str, int] = {}
    manifest_files = []

    # 1. Claude Code sessions
    cc_out = stage_dir / "claude-code"
    cc_out.mkdir(parents=True, exist_ok=True)
    if CLAUDE_DIR.exists():
        for idx, p in enumerate(sorted(CLAUDE_DIR.glob("*.jsonl"), key=lambda x: x.stat().st_mtime), 1):
            raw = p.read_text(encoding="utf-8", errors="replace")
            clean = scrub_text(raw, exact_secrets, counts)
            dst = cc_out / f"session_{idx:02d}_{p.name}"
            dst.write_text(clean, encoding="utf-8", newline="\n")
            manifest_files.append({"agent": "Claude Code", "file": str(dst.relative_to(stage_dir)), "bytes": dst.stat().st_size})

    # 2. Antigravity sessions
    ag_out = stage_dir / "antigravity"
    ag_out.mkdir(parents=True, exist_ok=True)
    for cid, slug in ANTIGRAVITY_SESSIONS:
        src = ANTIGRAVITY_BRAIN / cid / ".system_generated" / "logs" / "transcript.jsonl"
        if not src.exists():
            continue
        raw = src.read_text(encoding="utf-8", errors="replace")
        clean = scrub_text(raw, exact_secrets, counts)
        dst = ag_out / f"{slug}.jsonl"
        dst.write_text(clean, encoding="utf-8", newline="\n")
        manifest_files.append({"agent": "Antigravity", "file": str(dst.relative_to(stage_dir)), "bytes": dst.stat().st_size})

    # Write clean README inside archive
    readme = (
        "# Agent Session Trajectories — White Circle Halo Competition (`ft-gpt-oss`)\n\n"
        "Team lead: @lucyellu\n\n"
        "Includes all Claude Code and Antigravity sessions used to build, debug, train, and evaluate "
        "this submission. API keys, tokens, private keys, personal emails, and local Windows home paths "
        "were redacted without rewriting technical content.\n"
    )
    (stage_dir / "README.md").write_text(readme, encoding="utf-8", newline="\n")

    # Strict post-scrub verification scan across every file in stage_dir
    leaks = []
    for p in sorted(stage_dir.rglob("*")):
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for s in exact_secrets:
            if s in txt:
                leaks.append((str(p.relative_to(stage_dir)), "exact_secret"))
        for name, pat in VERIFY_PATTERNS:
            if pat.search(txt):
                leaks.append((str(p.relative_to(stage_dir)), name))
    if leaks:
        raise SystemExit(f"ABORT: Post-scrub verification found potential leaks: {leaks}")

    # Compress to trajectories.tar.gz with top-level `trajectories/` folder
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tar:
        tar.add(stage_dir, arcname="trajectories")

    summary = {
        "exact_secrets_checked": len(exact_secrets),
        "redactions_by_rule": counts,
        "post_scrub_leaks": 0,
        "sessions_packaged": len(manifest_files),
        "uncompressed_mb": round(sum(x["bytes"] for x in manifest_files) / (1024 * 1024), 2),
        "archive_path": str(out_tar.relative_to(REPO_ROOT)),
        "archive_mb": round(out_tar.stat().st_size / (1024 * 1024), 2),
        "files": manifest_files,
    }
    (REPO_ROOT / "logs" / "trajectories_audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
