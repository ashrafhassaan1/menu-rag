"""Tiny OpenAI-compatible chat client (Groq, Gemini's OpenAI-compat endpoint, OpenRouter, OpenAI...).

Default (planner + chef notes) is configured with env vars only; nothing is hardcoded:
  LLM_API_KEY (or GROQ_API_KEY)   LLM_BASE_URL (default Groq)   LLM_MODEL

For judge evaluation, a model can be given as "provider:model":
  groq:<model>    uses GROQ_API_KEY
  gemini:<model>  uses GEMINI_API_KEY (Google's OpenAI-compatible endpoint)
A bare model name uses the default configuration above.
"""
from __future__ import annotations

import os
import re
import time

import httpx

PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
}
_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, model: str | None = None, api_key: str | None = None, base_url: str | None = None,
                 timeout: float = 90.0):
        self.api_key = api_key or os.environ.get("LLM_API_KEY") or os.environ.get("GROQ_API_KEY")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL") or PROVIDERS["groq"][0]).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL") or "llama-3.3-70b-versatile"
        self.timeout = timeout
        if not self.api_key:
            raise LLMError("No API key: set LLM_API_KEY (or GROQ_API_KEY) in your environment.")

    @classmethod
    def from_spec(cls, spec: str) -> "LLM":
        """'gemini:model' / 'groq:model' / bare 'model' (default endpoint)."""
        prefix, sep, model = spec.partition(":")
        if sep and prefix in PROVIDERS:
            base, key_env = PROVIDERS[prefix]
            key = os.environ.get(key_env)
            if not key:
                raise LLMError(f"Set {key_env} in your environment to use '{prefix}:' models.")
            return cls(model=model, api_key=key, base_url=base)
        return cls(model=spec)

    def chat(self, system: str, user: str, json_mode: bool = False, temperature: float = 0.1,
             max_tokens: int = 900) -> str:
        body = {"model": self.model, "temperature": temperature, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        last = None
        for attempt in range(5):  # free tiers rate-limit; back off on 429 / 5xx
            try:
                r = httpx.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout,
                               headers={"Authorization": f"Bearer {self.api_key}"})
                if r.status_code in (429, 500, 502, 503):
                    wait = float(r.headers.get("retry-after", 0) or 0) or 2 ** (attempt + 2)
                    time.sleep(min(wait, 60)); last = f"HTTP {r.status_code}"; continue
                if r.status_code == 400 and "response_format" in body:
                    body.pop("response_format")  # some providers/models reject JSON mode: retry plain
                    last = f"HTTP 400 {r.text[:120]}"; continue
                if r.status_code >= 400:  # 401/403/404/...: retrying will not help; show the provider's message
                    raise LLMError(f"HTTP {r.status_code} from {self.base_url} (model {self.model}): {r.text[:300]}")
                text = r.json()["choices"][0]["message"]["content"] or ""
                if not text.strip():
                    raise LLMError(f"empty reply (model {self.model}); finish_reason="
                                   f"{r.json()['choices'][0].get('finish_reason')}. Thinking models can use up max_tokens.")
                m = _FENCE.match(text)  # some models wrap JSON in ```json fences
                return m.group(1) if m else text
            except LLMError:
                raise
            except (httpx.HTTPError, KeyError, ValueError) as e:
                last = str(e); time.sleep(1)
        raise LLMError(f"LLM call failed after retries: {last}")
