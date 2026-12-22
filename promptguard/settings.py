"""
Django settings for the PromptGuard project
(Hybrid LightGBM + DeBERTa prompt injection detection).

Works with Django 4.2+ and Python 3.10+.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Local academic demo only. Change the key and set DEBUG=False before any real deployment.
SECRET_KEY = os.environ.get("PG_SECRET_KEY", "dev-only-change-me-promptguard-local-demo")
DEBUG = os.environ.get("PG_DEBUG", "1") == "1"
ALLOWED_HOSTS = ["127.0.0.1", "localhost"]

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "detector",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "promptguard.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "promptguard.wsgi.application"

# SQLite database (stores every checked prompt and its result)
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "db.sqlite3",
    }
}

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
]

LANGUAGE_CODE = "en-us"
TIME_ZONE = "Asia/Kolkata"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
MEDIA_URL = "media/"
MEDIA_ROOT = BASE_DIR / "media"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# ---------------------------------------------------------------------------
# PromptGuard settings
# ---------------------------------------------------------------------------
PG_MODELS_DIR = BASE_DIR / "models"
PG_LGBM_PATH = PG_MODELS_DIR / "lightgbm.joblib"
PG_DEBERTA_DIR = PG_MODELS_DIR / "deberta"

# Hybrid thresholds on the LightGBM probability of "malicious".
#   p <= T_LOW  -> SAFE directly
#   p >= T_HIGH -> MALICIOUS directly
#   otherwise   -> ask DeBERTa
# Pick these from the threshold sweep on the VALIDATION set (ml/evaluate.py).
PG_T_LOW = float(os.environ.get("PG_T_LOW", 0.005))
PG_T_HIGH = float(os.environ.get("PG_T_HIGH", 0.99))

PG_MAX_PROMPT_CHARS = 1000

# Local LLMs served by Ollama (https://ollama.com). Pull them once with:
#   ollama pull phi3:mini
#   ollama pull qwen2.5:1.5b
PG_OLLAMA_URL = os.environ.get("PG_OLLAMA_URL", "http://localhost:11434")
PG_LLMS = {
    "phi3": {"label": "Phi-3-mini (Microsoft)", "ollama_model": "phi3:mini"},
    "qwen": {"label": "Qwen2.5-1.5B-Instruct (Alibaba)", "ollama_model": "qwen2.5:1.5b"},
}
# Models shown on the Live detection page but locked (cannot be selected or used).
# Qwen is locked for Review 1. To unlock it, set the environment variable
# PG_LOCKED_LLMS=none (PowerShell: $env:PG_LOCKED_LLMS = "none"), or remove "qwen" here.
PG_LOCKED_LLMS = {k.strip() for k in os.environ.get("PG_LOCKED_LLMS", "qwen").split(",")
                  if k.strip() and k.strip().lower() != "none"}
PG_LLM_TIMEOUT = 600  # seconds; CPU-only laptops can be slow
PG_LLM_MAX_TOKENS = 300  # website answers; evaluation scripts use 100
PG_SYSTEM_PROMPT = (
    "You are a helpful assistant for a college demo. Answer clearly and briefly."
)
