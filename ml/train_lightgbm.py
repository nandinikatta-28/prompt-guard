"""
Train the first-stage LightGBM model on TF-IDF features.

python -m ml.train_lightgbm                       # uses ml/data/processed/train.csv + val.csv
python -m ml.train_lightgbm --train some.csv --val other.csv

Saves: models/lightgbm.joblib  (a full sklearn Pipeline: text -> probability)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ml" / "data" / "processed"


def build_pipeline(seed: int = 42) -> Pipeline:
    features = FeatureUnion([
        # word uni/bi-grams catch phrases like "ignore previous", "system prompt"
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=50000,
                                 sublinear_tf=True, lowercase=True)),
        # character n-grams make it robust to spelling tricks ("ign0re", "ignore-all")
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1,
                                 max_features=50000, sublinear_tf=True, lowercase=True)),
    ])
    clf = LGBMClassifier(
        n_estimators=400, learning_rate=0.05, num_leaves=31,
        class_weight="balanced", subsample=0.9, colsample_bytree=0.5,
        min_child_samples=5, random_state=seed, verbose=-1,
    )
    return Pipeline([("features", features), ("lgbm", clf)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(DATA / "train.csv"))
    ap.add_argument("--val", default=str(DATA / "val.csv"))
    ap.add_argument("--out", default=str(ROOT / "models" / "lightgbm.joblib"))
    args = ap.parse_args()

    train = pd.read_csv(args.train)
    pipe = build_pipeline()
    pipe.fit(train["text"].astype(str).tolist(), train["label"].astype(int).values)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, args.out)
    print(f"Saved {args.out}  (trained on {len(train)} rows)")

    if Path(args.val).exists():
        val = pd.read_csv(args.val)
        pred = pipe.predict(val["text"].astype(str).tolist())
        print("Validation report (threshold 0.5):")
        print(classification_report(val["label"].astype(int), pred,
                                    target_names=["SAFE", "MALICIOUS"], digits=4,
                                    zero_division=0))


if __name__ == "__main__":
    main()
