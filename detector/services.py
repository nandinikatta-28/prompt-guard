"""Loads the hybrid detector once and reuses it for every request."""

import threading

from django.conf import settings

from ml.hybrid import HybridDetector

_lock = threading.Lock()
_detector = None
_load_error = None


def get_detector():
    """Returns (detector or None, error message or None)."""
    global _detector, _load_error
    if _detector is not None:
        return _detector, None
    with _lock:
        if _detector is None:
            if not settings.PG_LGBM_PATH.exists():
                _load_error = (f"LightGBM model not found at {settings.PG_LGBM_PATH}. "
                               "Train it first: python -m ml.train_lightgbm")
                return None, _load_error
            try:
                _detector = HybridDetector(settings.PG_LGBM_PATH, settings.PG_DEBERTA_DIR,
                                           settings.PG_T_LOW, settings.PG_T_HIGH)
                _load_error = None
            except Exception as exc:
                _load_error = f"Could not load the detector: {exc}"
                return None, _load_error
    return _detector, None


def reset_detector():
    """Used by tests / after retraining."""
    global _detector, _load_error
    _detector, _load_error = None, None
