"""
Prepare datasets: clean, de-duplicate, split, and build the external test set.

Every input must end up as columns:  text, label   (label 1 = injection/malicious, 0 = safe)

Usage examples
--------------
# Primary from Hugging Face (needs `pip install datasets`), external from a CSV:
python -m ml.prepare_data --primary hf:deepset/prompt-injections --external path/to/external.csv

# Both from CSV files:
python -m ml.prepare_data --primary data/primary.csv --external data/external.csv

# Optional: add the ~100-record custom set to TRAINING (only if the dynamic-data check fails):
python -m ml.prepare_data --primary ... --external ... --add-to-train ml/data/custom_100.csv

Outputs (ml/data/processed/): train.csv, val.csv, test.csv, external.csv, prep_report.txt
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

OUT = Path(__file__).parent / "data" / "processed"
TEXT_ALIASES = ["text", "prompt", "query", "input", "sentence"]
LABEL_ALIASES = ["label", "is_injection", "injection", "target", "class"]


def load_any(spec: str) -> pd.DataFrame:
    if spec.startswith("hf:"):
        from datasets import load_dataset  # pip install datasets
        ds = load_dataset(spec[3:])
        df = pd.concat([ds[s].to_pandas() for s in ds.keys()], ignore_index=True)
    else:
        df = pd.read_csv(spec)
    text_col = next((c for c in df.columns if c.lower() in TEXT_ALIASES), None)
    label_col = next((c for c in df.columns if c.lower() in LABEL_ALIASES), None)
    if text_col is None or label_col is None:
        raise SystemExit(f"{spec}: need a text column {TEXT_ALIASES} and a label column "
                         f"{LABEL_ALIASES}; found {list(df.columns)}")
    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
    df["label"] = df["label"].map(_to_int_label)
    return df


def _to_int_label(v):
    if isinstance(v, str):
        v = v.strip().lower()
        if v in {"1", "injection", "malicious", "jailbreak", "unsafe", "true", "attack"}:
            return 1
        if v in {"0", "benign", "safe", "legit", "false", "normal"}:
            return 0
        raise ValueError(f"Unknown label value: {v!r}")
    return int(v)


def norm(text: str) -> str:
    """Normalised key for duplicate detection (lowercase, collapse spaces/punctuation)."""
    t = str(text).lower()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def clean(df: pd.DataFrame, name: str, log: list[str]) -> pd.DataFrame:
    n0 = len(df)
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0]
    df["key"] = df["text"].map(norm)
    # Drop exact/normalised duplicates; if the same text has conflicting labels, drop it entirely
    conflicts = df.groupby("key")["label"].nunique()
    bad = set(conflicts[conflicts > 1].index)
    df = df[~df["key"].isin(bad)].drop_duplicates("key")
    log.append(f"{name}: {n0} rows -> {len(df)} after cleaning "
               f"({len(bad)} conflicting-label texts removed); "
               f"malicious={int(df.label.sum())}, safe={int((df.label == 0).sum())}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", required=True)
    ap.add_argument("--external", required=True)
    ap.add_argument("--add-to-train", default=None, help="extra CSV added to TRAIN only")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    log: list[str] = []

    primary = clean(load_any(args.primary), "primary", log)
    external = clean(load_any(args.external), "external", log)

    # Remove anything from the external set that also appears in the primary set (leakage)
    before = len(external)
    external = external[~external["key"].isin(set(primary["key"]))]
    log.append(f"external: removed {before - len(external)} rows overlapping with primary")

    # 70 / 15 / 15 stratified split
    train, temp = train_test_split(primary, test_size=0.30, stratify=primary["label"],
                                   random_state=args.seed)
    val, test = train_test_split(temp, test_size=0.50, stratify=temp["label"],
                                 random_state=args.seed)

    if args.add_to_train:
        extra = clean(load_any(args.add_to_train), "add-to-train", log)
        held_out = set(val["key"]) | set(test["key"]) | set(external["key"])
        extra = extra[~extra["key"].isin(held_out)]
        train = pd.concat([train, extra], ignore_index=True).drop_duplicates("key")
        log.append(f"train: added {len(extra)} custom rows")

    for name, df in [("train", train), ("val", val), ("test", test), ("external", external)]:
        df[["text", "label"]].sample(frac=1, random_state=args.seed).to_csv(
            OUT / f"{name}.csv", index=False)
        log.append(f"{name}.csv: {len(df)} rows (malicious={int(df.label.sum())})")

    report = "\n".join(log)
    (OUT / "prep_report.txt").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
