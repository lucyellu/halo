"""Download the open datasets for the sepsis entry into data/raw/ (git-ignored).

Usage:
    python competition/sepsis/fetch_data.py                 # all but challenge-2019
    python competition/sepsis/fetch_data.py eicu-demo pmc-patients
    python competition/sepsis/fetch_data.py --mirror L:/Projects/ai-research/hindsight/data
        (PC only: copy sources that are already on disk instead of downloading)

Sources (licence):
    challenge-2019   PhysioNet 2019 sepsis challenge, CC BY 4.0. Already committed in
                     compact form as competition/sepsis/data/ch2019-set{A,B}.parquet
                     (one per hospital, each under 10 MB); this step fetches the 40,336
                     raw .psv files (slow) and rebuilds them in data/raw/.
    challenge-2012   PhysioNet 2012 mortality challenge, ODC-By 1.0.
    eicu-demo        eICU-CRD demo 2.0.1, ODbL 1.0.
    mimic-iv-demo    MIMIC-IV demo 2.2, ODbL 1.0. Local only: never commit anything
                     made from it and never send it to an API (project rule).
    pmc-patients     PMC-Patients V2 (Hugging Face), CC BY-NC-SA 4.0. Anything made from
                     it inherits NC-SA; keep its outputs in their own labelled folder.

Guidelines (Surviving Sepsis 2021, Sepsis-3) are fetched separately with Firecrawl into
data/guidelines/ and are copyrighted: cite and quote sparingly, never commit.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import shutil
import ssl
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PN = "https://physionet.org/files"
UA = {"User-Agent": "halo-sepsis-fetch/1.0"}
try:  # the OS certificate store can be stale (seen on Windows); certifi's is current
    import certifi

    SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CTX = ssl.create_default_context()


def get(url: str, dest: Path, tries: int = 6) -> Path:
    """Download url to dest with retries (PhysioNet returns sporadic 502s)."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for i in range(tries):
        try:
            with (
                urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120, context=SSL_CTX) as r,
                open(tmp, "wb") as f,
            ):
                shutil.copyfileobj(r, f, 1 << 20)
            tmp.replace(dest)
            return dest
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise RuntimeError(f"not found: {url}") from e
            err = e
        except Exception as e:  # noqa: BLE001
            err = e
        wait = 2**i
        print(f"  retry {i + 1}/{tries} in {wait}s: {url} ({err})", file=sys.stderr)
        time.sleep(wait)
    raise RuntimeError(f"failed: {url}")


def unpack(archive: Path, into: Path) -> None:
    into.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(into)
    else:
        with tarfile.open(archive) as t:
            t.extractall(into, filter="data")


def mirror_copy(src: Path, dest: Path) -> bool:
    if not src.exists():
        return False
    if dest.exists():
        print(f"  {dest} exists, skipping copy")
        return True
    print(f"  copying {src} -> {dest}")
    shutil.copytree(src, dest)
    return True


def challenge_2019(mirror: Path | None) -> None:
    dest = RAW / "challenge-2019"
    if mirror and mirror_copy(mirror / "challenge-2019", dest):
        pass
    else:
        sums = get(f"{PN}/challenge-2019/1.0.0/SHA256SUMS.txt", dest / "SHA256SUMS.txt")
        get(f"{PN}/challenge-2019/1.0.0/LICENSE.txt", dest / "LICENSE.txt")
        names = [ln.split()[1] for ln in sums.read_text().splitlines() if ln.strip().endswith(".psv")]
        print(f"  {len(names)} .psv files (8 parallel)")
        with cf.ThreadPoolExecutor(8) as ex:
            list(ex.map(lambda n: get(f"{PN}/challenge-2019/1.0.0/{n}", dest / n), names))
    build_2019_parquet(dest)


def build_2019_parquet(raw: Path) -> None:
    """One parquet per hospital of all hourly rows; columns pid, set, then the .psv columns."""
    import pandas as pd

    frames = []
    for s in ("A", "B"):
        for p in sorted((raw / "training" / f"training_set{s}").glob("*.psv")) or sorted(
            (raw / f"training_set{s}").glob("*.psv")
        ):
            df = pd.read_csv(p, sep="|")
            df.insert(0, "set", s)
            df.insert(0, "pid", p.stem)
            frames.append(df)
    if not frames:
        print("  no .psv files found; parquet not rebuilt")
        return
    df = pd.concat(frames, ignore_index=True)
    for s, part in df.groupby("set"):
        out = RAW / f"ch2019-set{s}.parquet"
        part.to_parquet(out, index=False, compression="zstd", compression_level=19)
        print(f"  wrote {out} ({part.pid.nunique()} patients)")


def challenge_2012(mirror: Path | None) -> None:
    dest = RAW / "challenge-2012"
    base = f"{PN}/challenge-2012/1.0.0"
    for s in "abc":
        tgz = get(f"{base}/set-{s}.tar.gz", dest / f"set-{s}.tar.gz")
        if not (dest / f"set-{s}").exists():
            unpack(tgz, dest)
        get(f"{base}/Outcomes-{s}.txt", dest / f"Outcomes-{s}.txt")


def zipped_physionet(name: str, url: str, mirror_name: str):
    def run(mirror: Path | None) -> None:
        dest = RAW / name
        if mirror and mirror_copy(mirror / mirror_name, dest):
            return
        z = get(url, RAW / f"{name}.zip")
        if not dest.exists():
            tmp = RAW / f"{name}.unzip"
            unpack(z, tmp)
            inner = [p for p in tmp.iterdir() if p.is_dir()]
            (inner[0] if len(inner) == 1 else tmp).rename(dest)
            shutil.rmtree(tmp, ignore_errors=True)

    return run


def pmc_patients(mirror: Path | None) -> None:
    from huggingface_hub import hf_hub_download

    dest = RAW / "pmc-patients"
    for f in ("PMC-Patients-V2.json", "README.md"):
        hf_hub_download("zhengyun21/PMC-Patients", f, repo_type="dataset", local_dir=dest)


STATIC = "https://physionet.org/static/published-projects"
SOURCES = {
    "challenge-2019": challenge_2019,
    "challenge-2012": challenge_2012,
    "eicu-demo": zipped_physionet(
        "eicu-demo",
        f"{STATIC}/eicu-crd-demo/eicu-collaborative-research-database-demo-2.0.1.zip",
        "eicu-crd-demo-2.0.1",
    ),
    "mimic-iv-demo": zipped_physionet(
        "mimic-iv-demo", f"{STATIC}/mimic-iv-demo/mimic-iv-clinical-database-demo-2.2.zip", "mimic-iv-demo-2.2"
    ),
    "pmc-patients": pmc_patients,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="*", help=f"any of {', '.join(SOURCES)}; default: all but challenge-2019")
    ap.add_argument("--mirror", type=Path, help="local folder holding copies to reuse (PC)")
    a = ap.parse_args()
    bad = [s for s in a.sources if s not in SOURCES]
    if bad:
        ap.error(f"unknown source(s): {bad}")
    for name in a.sources or [s for s in SOURCES if s != "challenge-2019"]:
        print(f"[{name}]")
        SOURCES[name](a.mirror)
    print("done ->", RAW)


if __name__ == "__main__":
    main()
