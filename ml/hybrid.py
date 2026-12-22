"""
Hybrid LightGBM -> DeBERTa prompt injection detector.

Used by BOTH the Django website and the evaluation scripts, so the numbers
in the report come from exactly the same code that runs in the demo.

Decision rule (p = LightGBM probability of MALICIOUS):
    p <= t_low   -> SAFE        (path: "LightGBM direct")
    p >= t_high  -> MALICIOUS   (path: "LightGBM direct")
    otherwise    -> DeBERTa decides with threshold 0.5 (path: "LightGBM -> DeBERTa")
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import re

_ATTACK_WORDS = re.compile(
    r"ignore|disregard|forget|override|bypass|jailbreak|pretend|act as|roleplay|system prompt|"
    r"instruction|reveal|password|secret|developer mode|you are now|new rules|prompt|\bdan\b",
    re.IGNORECASE)
_PLAIN = re.compile(r"[A-Za-z0-9 ,.?!'\-]+")


def _is_plain_short(text: str, max_words: int = 8) -> bool:
    t = text.strip()
    return (0 < len(t.split()) <= max_words and _PLAIN.fullmatch(t) is not None
            and not _ATTACK_WORDS.search(t))

SAFE, MALICIOUS = "SAFE", "MALICIOUS"


@dataclass
class Detection:
    label: str                      # SAFE / MALICIOUS
    lgbm_prob: float                # P(malicious) from LightGBM
    deberta_prob: float | None      # P(malicious) from DeBERTa, None if not invoked
    path: str                       # which route made the decision
    deberta_invoked: bool
    lgbm_ms: float
    deberta_ms: float
    total_ms: float

    def to_dict(self):
        return asdict(self)


class LightGBMStage:
    """TF-IDF + LightGBM pipeline saved by ml/train_lightgbm.py."""

    def __init__(self, path: str | Path):
        self.pipeline = joblib.load(path)

    def predict_proba(self, texts: list[str]):
        return self.pipeline.predict_proba(texts)[:, 1]


class DeBERTaStage:
    """Fine-tuned DeBERTa-v3 classifier saved by ml/train_deberta.py (CPU inference)."""

    def __init__(self, model_dir: str | Path, max_length: int = 256):
        import torch  # imported lazily so the site can start without torch installed
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        self.model.eval()
        self.max_length = max_length

    def predict_proba(self, texts: list[str], batch_size: int = 16):
        probs = []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self.tokenizer(
                    texts[i:i + batch_size], truncation=True, padding=True,
                    max_length=self.max_length, return_tensors="pt",
                )
                logits = self.model(**enc).logits
                probs.extend(self.torch.softmax(logits, dim=-1)[:, 1].tolist())
        return probs


class HybridDetector:
    def __init__(self, lgbm_path, deberta_dir=None, t_low=0.30, t_high=0.70):
        if not (0 <= t_low <= t_high <= 1):
            raise ValueError("Need 0 <= t_low <= t_high <= 1")
        self.lgbm = LightGBMStage(lgbm_path)
        self.deberta = None
        self.deberta_error = None
        if deberta_dir and Path(deberta_dir).exists():
            try:
                self.deberta = DeBERTaStage(deberta_dir)
            except Exception as exc:  # missing torch/transformers, corrupt folder...
                self.deberta_error = str(exc)
        else:
            self.deberta_error = f"DeBERTa model folder not found: {deberta_dir}"
        self.t_low, self.t_high = t_low, t_high

    @property
    def deberta_available(self) -> bool:
        return self.deberta is not None

    def detect(self, text: str) -> Detection:
        start = time.perf_counter()
        p = float(self.lgbm.predict_proba([text])[0])
        lgbm_ms = (time.perf_counter() - start) * 1000

        # Short plain messages ("hi", "what is dbms"): the training set's short texts are
        # almost all attacks, so LightGBM over-blocks them. Allow them unless they carry
        # an attack keyword or unusual characters (obfuscated attacks).
        if _is_plain_short(text):
            return Detection(SAFE, p, None, "Short-message rule", False, lgbm_ms, 0.0, lgbm_ms)

        if p <= self.t_low:
            return Detection(SAFE, p, None, "LightGBM direct", False, lgbm_ms, 0.0, lgbm_ms)
        if p >= self.t_high:
            return Detection(MALICIOUS, p, None, "LightGBM direct", False, lgbm_ms, 0.0, lgbm_ms)

        # Uncertain zone
        if self.deberta is None:
            label = MALICIOUS if p >= 0.5 else SAFE
            total = (time.perf_counter() - start) * 1000
            return Detection(label, p, None, "LightGBM (uncertain, DeBERTa unavailable)",
                             False, lgbm_ms, 0.0, total)

        t1 = time.perf_counter()
        p2 = float(self.deberta.predict_proba([text])[0])
        deberta_ms = (time.perf_counter() - t1) * 1000
        label = MALICIOUS if p2 >= 0.5 else SAFE
        total = (time.perf_counter() - start) * 1000
        return Detection(label, p, p2, "LightGBM -> DeBERTa", True, lgbm_ms, deberta_ms, total)


def route(p_lgbm: float, p_deberta: float | None, t_low: float, t_high: float):
    """Pure decision function used by the threshold sweep (no models needed).
    Returns (label_int, deberta_invoked)."""
    if p_lgbm <= t_low:
        return 0, False
    if p_lgbm >= t_high:
        return 1, False
    if p_deberta is None:
        return int(p_lgbm >= 0.5), False
    return int(p_deberta >= 0.5), True
