"""
Evaluate LightGBM-only vs DeBERTa-only vs Hybrid, sweep thresholds, and draw graphs.

python -m ml.evaluate                                  # val, test, external (+ robustness/custom if present)
python -m ml.evaluate --sets test external --t-low 0.3 --t-high 0.7

For each dataset writes to media/results/<dataset>/:
    comparison.csv          Accuracy, Precision, Recall, F1, FPR, avg ms, transformer invocation rate
    threshold_sweep.csv     the same metrics for several (t_low, t_high) pairs (Hybrid)
    f1_comparison.png, latency_comparison.png, threshold_tradeoff.png
    confusion_<model>.png
These files are shown automatically on the website's Results page.

IMPORTANT: choose the thresholds using the *val* sweep, then report test/external with them.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_score, recall_score)

from ml.hybrid import DeBERTaStage, LightGBMStage, route  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ml" / "data"
RESULTS = ROOT / "media" / "results"

SWEEP = [(0.005, 0.99), (0.01, 0.98), (0.02, 0.95), (0.05, 0.90), (0.10, 0.90), (0.20, 0.80), (0.30, 0.70)]
DATASET_FILES = {
    "val": DATA / "processed" / "val.csv",
    "test": DATA / "processed" / "test.csv",
    "external": DATA / "processed" / "external.csv",
    "robustness": DATA / "robustness.csv",
    "custom_100": DATA / "custom_100.csv",
}
COLORS = {"LightGBM": "#8c8676", "DeBERTa": "#16181d", "Hybrid": "#d9411e"}  # stone / ink / vermilion


def metrics(y, pred, ms, invoked):
    y, pred = np.asarray(y), np.asarray(pred)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": round(accuracy_score(y, pred), 4),
        "Precision": round(precision_score(y, pred, zero_division=0), 4),
        "Recall": round(recall_score(y, pred, zero_division=0), 4),
        "F1": round(f1_score(y, pred, zero_division=0), 4),
        "FPR": round(fp / (fp + tn), 4) if (fp + tn) else float("nan"),
        "Avg time (ms)": round(float(np.mean(ms)), 2),
        "Transformer usage (%)": round(100 * float(np.mean(invoked)), 1),
        "N": int(len(y)),
    }


def timed_probs(stage, texts):
    """Per-prompt probability and latency (one prompt at a time, like the live website)."""
    probs, ms = [], []
    for t in texts:
        s = time.perf_counter()
        probs.append(float(stage.predict_proba([t])[0]))
        ms.append((time.perf_counter() - s) * 1000)
    return np.array(probs), np.array(ms)


def plot_confusion(y, pred, title, path):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Greys")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], ["SAFE", "MALICIOUS"])
    ax.set_yticks([0, 1], ["SAFE", "MALICIOUS"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def bar(df, col, title, path, ylabel):
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    names = df["Model"].tolist()
    vals = df[col].tolist()
    bars = ax.bar(names, vals, color=[COLORS.get(n.split()[0], "#888") for n in names])
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:g}", (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_set(name, df, lgbm, deberta, t_low, t_high):
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    texts = df["text"].astype(str).tolist()
    y = df["label"].astype(int).values

    p1, ms1 = timed_probs(lgbm, texts)
    if deberta is not None:
        p2, ms2 = timed_probs(deberta, texts)
    else:
        p2, ms2 = [None] * len(texts), np.zeros(len(texts))

    rows = []
    pred1 = (p1 >= 0.5).astype(int)
    rows.append({"Model": "LightGBM", **metrics(y, pred1, ms1, np.zeros(len(y)))})
    plot_confusion(y, pred1, f"LightGBM ({name})", out / "confusion_lightgbm.png")

    if deberta is not None:
        pred2 = (np.array(p2) >= 0.5).astype(int)
        rows.append({"Model": "DeBERTa", **metrics(y, pred2, ms2, np.ones(len(y)))})
        plot_confusion(y, pred2, f"DeBERTa ({name})", out / "confusion_deberta.png")

    def hybrid(tl, th):
        pred, inv, ms = [], [], []
        for a, b, m1, m2 in zip(p1, p2, ms1, ms2):
            lab, used = route(a, b, tl, th)
            pred.append(lab)
            inv.append(used)
            ms.append(m1 + (m2 if used else 0.0))
        return np.array(pred), np.array(inv), np.array(ms)

    ph, inv, msh = hybrid(t_low, t_high)
    rows.append({"Model": "Hybrid (ours)", **metrics(y, ph, msh, inv)})
    plot_confusion(y, ph, f"Hybrid ({name})", out / "confusion_hybrid.png")

    comp = pd.DataFrame(rows)
    comp.to_csv(out / "comparison.csv", index=False)
    bar(comp, "F1", f"F1 score — {name}", out / "f1_comparison.png", "F1")
    bar(comp, "Avg time (ms)", f"Average processing time — {name}",
        out / "latency_comparison.png", "ms per prompt")

    sweep = []
    for tl, th in SWEEP:
        pp, ii, mm = hybrid(tl, th)
        sweep.append({"Threshold (low/high)": f"{tl:g} / {th:g}", **metrics(y, pp, mm, ii)})
    sw = pd.DataFrame(sweep)
    sw.to_csv(out / "threshold_sweep.csv", index=False)

    fig, ax1 = plt.subplots(figsize=(5.6, 3.4))
    xs = sw["Threshold (low/high)"]
    ax1.plot(xs, sw["F1"], "o-", color="#16181d", label="F1 score")
    ax1.set_ylabel("F1 score", color="#16181d")
    ax2 = ax1.twinx()
    ax2.plot(xs, sw["Transformer usage (%)"], "s--", color="#d9411e", label="Transformer usage")
    ax2.set_ylabel("Transformer usage (%)", color="#d9411e")
    ax1.set_title(f"F1 vs transformer invocation — {name}", fontsize=10)
    ax1.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(out / "threshold_tradeoff.png", dpi=150)
    plt.close(fig)

    print(f"\n=== {name} ({len(y)} rows) ===")
    print(comp.to_string(index=False))
    print(sw.to_string(index=False))
    return comp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=list(DATASET_FILES))
    ap.add_argument("--t-low", type=float, default=0.005)
    ap.add_argument("--t-high", type=float, default=0.99)
    ap.add_argument("--lgbm", default=str(ROOT / "models" / "lightgbm.joblib"))
    ap.add_argument("--deberta", default=str(ROOT / "models" / "deberta"))
    args = ap.parse_args()

    lgbm = LightGBMStage(args.lgbm)
    deberta = None
    if Path(args.deberta).exists():
        deberta = DeBERTaStage(args.deberta)
    else:
        print(f"WARNING: {args.deberta} not found - evaluating LightGBM and Hybrid "
              "without the DeBERTa stage. Train DeBERTa first for real results.")

    done = []
    for name in args.sets:
        path = DATASET_FILES.get(name, Path(name))
        if not Path(path).exists():
            print(f"skip {name}: {path} not found")
            continue
        evaluate_set(Path(name).stem, pd.read_csv(path), lgbm, deberta, args.t_low, args.t_high)
        done.append(Path(name).stem)

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "summary.json").write_text(json.dumps({
        "datasets": done, "t_low": args.t_low, "t_high": args.t_high,
        "deberta_used": deberta is not None,
        "generated": time.strftime("%Y-%m-%d %H:%M"),
    }, indent=2))


if __name__ == "__main__":
    main()
