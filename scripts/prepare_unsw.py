"""Download and decode the UNSW-NB15 train/test partitions into standard UNSW-NB15 CSVs.

Source: the feature-coded mirror at https://github.com/InitRoot/UNSW_NB15, which
contains the official partition files with ``proto``/``service``/``state`` integer-coded
as ``xProt``/``xServ``/``xState`` and the ``attack_cat`` column removed. This script:

1. downloads ``UNSW_NB15.zip`` and ``Feature Coding.txt`` (skipped if already present);
2. decodes the coded categorical columns back to their original strings;
3. fixes the mirror's swapped file names (its "testing-set" holds the 175,341-row
   official training partition, its "training-set" the 82,332-row testing partition);
4. writes ``data/raw/unsw_nb15_train.csv`` and ``data/raw/unsw_nb15_test.csv``.

Usage:  python scripts/prepare_unsw.py

Cite: Moustafa, N. & Slay, J. "UNSW-NB15: a comprehensive data set for network
intrusion detection systems." MilCIS 2015.
"""

from __future__ import annotations

import io
import re
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
BASE_URL = "https://raw.githubusercontent.com/InitRoot/UNSW_NB15/master/"
ZIP_NAME = "UNSW_NB15.zip"
CODING_NAME = "Feature Coding.txt"
OFFICIAL_TRAIN_ROWS = 175_341
OFFICIAL_TEST_ROWS = 82_332


def _fetch(name: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    url = BASE_URL + urllib.request.quote(name)
    print(f"Downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as resp:
        dest.write_bytes(resp.read())
    return dest


def parse_coding(text: str) -> Dict[str, Dict[int, str]]:
    """Parse 'N IF field= "value"' lines into {field: {code: value}}."""
    maps: Dict[str, Dict[int, str]] = {"proto": {}, "service": {}, "state": {}}
    for code, field, value in re.findall(r'^(\d+) IF (\w+)= "([^"]*)"', text, flags=re.MULTILINE):
        if field in maps:
            maps[field][int(code)] = value
    return maps


def decode(df: pd.DataFrame, maps: Dict[str, Dict[int, str]], prefix: str) -> pd.DataFrame:
    out = df.copy()
    other = {"proto": "other", "service": "-", "state": "OTHER"}
    for coded, field in (("xProt", "proto"), ("xServ", "service"), ("xState", "state")):
        out[field] = out[coded].map(maps[field]).fillna(other[field])
    out = out.drop(columns=["xProt", "xServ", "xState"])
    out.insert(0, "flow_id", [f"{prefix}-{i:06d}" for i in range(len(out))])
    out = out.drop(columns=["id"], errors="ignore")
    return out


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    zpath = _fetch(ZIP_NAME, RAW / ZIP_NAME)
    coding = _fetch(CODING_NAME, RAW / "unsw_feature_coding.txt").read_text(encoding="utf-8", errors="replace")
    maps = parse_coding(coding)

    frames = {}
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            if name.endswith(".csv"):
                frames[name] = pd.read_csv(io.BytesIO(z.read(name)), low_memory=False)

    by_rows = {len(df): df for df in frames.values()}
    if set(by_rows) != {OFFICIAL_TRAIN_ROWS, OFFICIAL_TEST_ROWS}:
        print(f"Unexpected partition sizes: {sorted(by_rows)}", file=sys.stderr)
        return 1

    train = decode(by_rows[OFFICIAL_TRAIN_ROWS], maps, "UNSW-TR")
    test = decode(by_rows[OFFICIAL_TEST_ROWS], maps, "UNSW-TE")
    train.to_csv(RAW / "unsw_nb15_train.csv", index=False)
    test.to_csv(RAW / "unsw_nb15_test.csv", index=False)
    for label, df in (("train", train), ("test", test)):
        counts = df["label"].value_counts().to_dict()
        print(f"{label}: {len(df):,} flows (benign={counts.get(0, 0):,}, attack={counts.get(1, 0):,}) "
              f"-> data/raw/unsw_nb15_{label}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
