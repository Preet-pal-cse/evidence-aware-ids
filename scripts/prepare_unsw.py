"""Download the official UNSW-NB15 train/test partitions into data/raw.

Primary source: original-format CSVs (string ``proto``/``service``/``state`` and the
``attack_cat`` column) mirrored at https://github.com/ushukkla/nospammers.
Fallback:       the feature-coded mirror at https://github.com/InitRoot/UNSW_NB15, whose
                coded categorical columns are decoded with its ``Feature Coding.txt``
                (that mirror lacks ``attack_cat``, so per-category reporting is unavailable).

Both mirrors ship the partition files with swapped names (the "testing-set" file holds the
175,341-row official training partition). Partitions are identified by row count.

Outputs: data/raw/unsw_nb15_train.csv (175,341 flows) and data/raw/unsw_nb15_test.csv (82,332 flows).

Usage:  python scripts/prepare_unsw.py [--source original|coded]

Cite: Moustafa, N. & Slay, J. "UNSW-NB15: a comprehensive data set for network
intrusion detection systems." MilCIS 2015.
"""

from __future__ import annotations

import argparse
import io
import re
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
ORIGINAL_BASE = "https://raw.githubusercontent.com/ushukkla/nospammers/master/"
CODED_BASE = "https://raw.githubusercontent.com/InitRoot/UNSW_NB15/master/"
OFFICIAL_TRAIN_ROWS = 175_341
OFFICIAL_TEST_ROWS = 82_332
EXPECTED_CATEGORIES = {"Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance", "Analysis",
                       "Backdoor", "Shellcode", "Worms"}


def _fetch(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"Downloading {url}")
    with urllib.request.urlopen(url, timeout=180) as resp:
        dest.write_bytes(resp.read())
    return dest


def _finalise(frames: List[pd.DataFrame]) -> int:
    by_rows = {len(df): df for df in frames}
    if set(by_rows) != {OFFICIAL_TRAIN_ROWS, OFFICIAL_TEST_ROWS}:
        print(f"Unexpected partition sizes: {sorted(by_rows)}", file=sys.stderr)
        return 1
    for label, rows, prefix in (("train", OFFICIAL_TRAIN_ROWS, "UNSW-TR"), ("test", OFFICIAL_TEST_ROWS, "UNSW-TE")):
        df = by_rows[rows].drop(columns=["id"], errors="ignore").copy()
        df.insert(0, "flow_id", [f"{prefix}-{i:06d}" for i in range(len(df))])
        if "attack_cat" in df:
            df["attack_cat"] = df["attack_cat"].fillna("Normal").astype(str).str.strip().replace({"": "Normal"})
        df.to_csv(RAW / f"unsw_nb15_{label}.csv", index=False)
        counts = df["label"].value_counts().to_dict()
        cats = df["attack_cat"].nunique() if "attack_cat" in df else 0
        print(f"{label}: {len(df):,} flows (benign={counts.get(0, 0):,}, attack={counts.get(1, 0):,}, "
              f"categories={cats}) -> data/raw/unsw_nb15_{label}.csv")
    return 0


def prepare_original() -> int:
    frames = []
    for name in ("UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv"):
        path = _fetch(ORIGINAL_BASE + name, RAW / f"orig_{name}")
        df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        required = {"proto", "service", "state", "label", "attack_cat", "dur", "sbytes", "dbytes"}
        if not required.issubset(df.columns):
            print(f"{name} is missing columns {sorted(required - set(df.columns))}", file=sys.stderr)
            return 1
        unexpected = set(df["attack_cat"].dropna().astype(str).str.strip()) - EXPECTED_CATEGORIES - {""}
        if unexpected:
            print(f"{name} has unexpected attack categories {sorted(unexpected)}", file=sys.stderr)
            return 1
        frames.append(df)
    return _finalise(frames)


def _parse_coding(text: str) -> Dict[str, Dict[int, str]]:
    maps: Dict[str, Dict[int, str]] = {"proto": {}, "service": {}, "state": {}}
    for code, fld, value in re.findall(r'^(\d+) IF (\w+)= "([^"]*)"', text, flags=re.MULTILINE):
        if fld in maps:
            maps[fld][int(code)] = value
    return maps


def prepare_coded() -> int:
    zpath = _fetch(CODED_BASE + "UNSW_NB15.zip", RAW / "UNSW_NB15.zip")
    coding = _fetch(CODED_BASE + urllib.request.quote("Feature Coding.txt"), RAW / "unsw_feature_coding.txt")
    maps = _parse_coding(coding.read_text(encoding="utf-8", errors="replace"))
    other = {"proto": "other", "service": "-", "state": "OTHER"}
    frames = []
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            if not name.endswith(".csv"):
                continue
            df = pd.read_csv(io.BytesIO(z.read(name)), low_memory=False)
            for coded, fld in (("xProt", "proto"), ("xServ", "service"), ("xState", "state")):
                df[fld] = df[coded].map(maps[fld]).fillna(other[fld])
            frames.append(df.drop(columns=["xProt", "xServ", "xState"]))
    return _finalise(frames)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", choices=["original", "coded"], default="original")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    if args.source == "original":
        try:
            rc = prepare_original()
            if rc == 0:
                return 0
        except Exception as exc:  # network / format problems -> fall back
            print(f"Original-format download failed ({exc}); falling back to the coded mirror.", file=sys.stderr)
    return prepare_coded()


if __name__ == "__main__":
    raise SystemExit(main())
