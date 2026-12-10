"""Thin, reliable, cost-aware wrapper around the Claude API (official `anthropic` SDK).

Design rules (see CLAUDE.md):
  * Optional: if the SDK or credentials are missing, callers get `None` and use a
    deterministic template instead. The ML prediction never depends on the LLM.
  * Cost: disk cache (identical prompt -> zero extra cost), low effort, small max_tokens,
    usage written to .cache/llm/usage.jsonl so spend is measurable.
  * Reliability: SDK retries (max_retries) + timeout, JSON-schema structured output,
    refusal handling with server-side fallback, typed error handling.

Environment variables:
  LLM_PROVIDER   anthropic (default) | off
  LLM_MODEL      default claude-opus-5-5 (set claude-haiku-5-5 for the cheapest option)
  LLM_EFFORT     default low
Credentials: `ant auth login` or ANTHROPIC_API_KEY.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "llm"
DEFAULT_MODEL = "claude-opus-5-5"


def _cache_key(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:32]


def llm_enabled() -> bool:
    if os.getenv("LLM_PROVIDER", "anthropic").lower() == "off":
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


def complete_json(system: str, user: str, schema: dict, max_tokens: int = 1500) -> dict | None:
    """Ask Claude for a JSON object matching `schema`. Returns None on any failure."""
    if not llm_enabled():
        return None
    import anthropic

    model = os.getenv("LLM_MODEL", DEFAULT_MODEL)
    effort = os.getenv("LLM_EFFORT", "low")
    payload = {"model": model, "effort": effort, "system": system, "user": user, "schema": schema}
    key = _cache_key(payload)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{key}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    client = anthropic.Anthropic(max_retries=3, timeout=60.0)
    start = time.perf_counter()
    try:
        response = client.beta.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": effort,
                           "format": {"type": "json_schema", "schema": schema}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.AuthenticationError:
        print("[genai] No valid Claude credentials (run `ant auth login` or set ANTHROPIC_API_KEY).")
        return None
    except anthropic.RateLimitError:
        print("[genai] Rate limited after retries; using template output.")
        return None
    except anthropic.APIStatusError as exc:
        print(f"[genai] API error {exc.status_code}: {exc.message}")
        return None
    except anthropic.APIConnectionError:
        print("[genai] Network error; using template output.")
        return None

    if response.stop_reason == "refusal":
        print("[genai] Request declined by the model; using template output.")
        return None
    if response.stop_reason == "max_tokens":
        print("[genai] Output truncated (max_tokens); using template output.")
        return None
    text = next((b.text for b in response.content if b.type == "text"), None)
    if text is None:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None

    cache_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
    with (CACHE_DIR / "usage.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({
            "ts": time.time(), "model": response.model, "key": key,
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "latency_s": round(time.perf_counter() - start, 2),
        }) + "\n")
    return data
