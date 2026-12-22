"""Minimal client for local LLMs served by Ollama (http://localhost:11434)."""

from __future__ import annotations

import time

import requests


class LLMError(Exception):
    pass


def chat(model: str, prompt: str, system: str, base_url: str = "http://localhost:11434",
         timeout: int = 600, max_tokens: int = 100) -> tuple[str, float]:
    """Send one prompt to an Ollama model. Returns (answer_text, seconds)."""
    start = time.perf_counter()
    try:
        resp = requests.post(
            f"{base_url.rstrip('/')}/api/chat",
            json={
                "model": model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "options": {"temperature": 0.2, "num_predict": max_tokens},
            },
            timeout=timeout,
        )
    except requests.ConnectionError as exc:
        raise LLMError(
            "Cannot reach Ollama. Start it (open the Ollama app or run `ollama serve`)."
        ) from exc
    except requests.Timeout as exc:
        raise LLMError(f"The LLM took longer than {timeout}s to answer.") from exc

    if resp.status_code == 404:
        raise LLMError(f"Model '{model}' is not installed. Run: ollama pull {model}")
    if resp.status_code != 200:
        raise LLMError(f"Ollama error {resp.status_code}: {resp.text[:200]}")
    answer = resp.json().get("message", {}).get("content", "").strip()
    return answer, time.perf_counter() - start
