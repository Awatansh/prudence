"""Provider router for the v2 planners (Gemini, Groq, Cerebras). Keys come from the environment (.env via raa.llm)
and are never logged.

A *role* names a model ("strong" = openai/gpt-oss-120b, "small" = openai/gpt-oss-20b, ...). Each model has one or
more routes (provider, provider model id). The router keeps a per-route request and token budget per minute, waits
when a budget is spent, backs off on a per-minute 429, and moves to the next route of the SAME model on a per-day 429,
a 402 (payment required) or repeated server errors. It never falls back to a different model: a KPI compares systems
on the same model. Every successful call records (provider, model) in `last_route` so the cache can log it.
"""
from __future__ import annotations

import os
import re
import sys
import threading
import time
from collections import deque

from raa.llm import GeminiLLM, LLMClient, LLMError

URLS = {"groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"), "cerebras": ("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY")}
# free-tier limits measured on 2026-12-11 (response headers / 429 texts), kept just under
LIMITS = {"groq": {"rpm": 28, "tpm": 7600}, "cerebras": {"rpm": 28, "tpm": 60000}, "gemini": {"rpm": 28, "tpm": 15000}}
ROUTES = {
    "openai/gpt-oss-120b": [("groq", "openai/gpt-oss-120b"), ("cerebras", "gpt-oss-120b")],
    "openai/gpt-oss-20b": [("groq", "openai/gpt-oss-20b")],
    "qwen/qwen3.8-27b": [("groq", "qwen/qwen3.8-27b"), ("cerebras", "qwen-3.8-27b")],
    "gemma-4-26b-a4b-it": [("gemini", "gemma-4-26b-a4b-it")],
    "gemma-4-31b-it": [("gemini", "gemma-4-31b-it")],
}
ROLES = {"strong": "openai/gpt-oss-120b", "small": "openai/gpt-oss-20b"}


class DayCap(RuntimeError):
    pass


class OpenAICompatLLM(LLMClient):
    """Groq / Cerebras chat completions (OpenAI-compatible)."""

    def __init__(self, provider, model, temperature=0.2, max_tokens=4096):
        import openai
        url, env = URLS[provider]
        if not os.environ.get(env):
            raise LLMError(f"{env} not set")
        self.client, self.model, self.t, self.mt = openai.OpenAI(base_url=url, api_key=os.environ[env], max_retries=0), model, temperature, max_tokens

    def complete_json(self, system, user):
        kw = {"reasoning_effort": "low"} if "gpt-oss" in self.model else {}
        try:
            r = self.client.chat.completions.create(model=self.model, temperature=self.t, max_tokens=self.mt, **kw,
                                                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        except Exception as e:  # openai.RateLimitError, APIStatusError, network
            raise LLMError(f"{type(e).__name__}: {str(e)[:400]}") from e
        self.used = getattr(r.usage, "total_tokens", 0) or 0
        return r.choices[0].message.content or ""


class _Budget:
    def __init__(self, rpm, tpm):
        self.rpm, self.tpm, self.ev, self.lock = rpm, tpm, deque(), threading.Lock()

    def take(self, tokens):
        while True:
            with self.lock:
                now = time.time()
                while self.ev and now - self.ev[0][0] > 60:
                    self.ev.popleft()
                used = sum(t for _, t in self.ev)
                if len(self.ev) < self.rpm and (used + tokens <= self.tpm or not self.ev):
                    self.ev.append((now, tokens))
                    return
                wait = 60 - (now - self.ev[0][0]) + 0.2
            time.sleep(max(0.2, wait))


_BUDGETS: dict = {}
_BLOCK = threading.Lock()


def _budget(provider, model):
    with _BLOCK:
        k = (provider, model)
        if k not in _BUDGETS:
            _BUDGETS[k] = _Budget(**LIMITS[provider])
        return _BUDGETS[k]


class Router(LLMClient):
    def __init__(self, model, temperature=0.2, max_tokens=4096):
        model = ROLES.get(model, model)
        if model not in ROUTES:
            raise LLMError(f"no route for model {model}")
        self.model, self.t, self.mt, self.dead, self.last_route = model, temperature, max_tokens, set(), None
        self._inner = {}

    def _client(self, provider, pm):
        if (provider, pm) not in self._inner:
            self._inner[(provider, pm)] = (GeminiLLM(model=pm, max_output_tokens=8192, temperature=self.t) if provider == "gemini"
                                           else OpenAICompatLLM(provider, pm, self.t, self.mt))
        return self._inner[(provider, pm)]

    def complete_json(self, system, user):
        est = (len(system) + len(user)) // 3 + 600  # tokens: prompt (chars/3, conservative) + expected output
        for provider, pm in ROUTES[self.model]:
            if (provider, pm) in self.dead:
                continue
            fails = 0
            while True:
                _budget(provider, pm).take(est)
                try:
                    c = self._client(provider, pm)
                    out = c.complete_json(system, user)
                    self.last_route = (provider, pm)
                    return out
                except LLMError as e:
                    s = str(e)
                    low = s.lower()
                    if "402" in s or "payment" in low or "per day" in low or "perday" in low or "tokens per day" in low or "(rpd)" in low:
                        print(f"router: {provider}/{pm} unavailable ({s[:120]!r}); next route", file=sys.stderr, flush=True)
                        self.dead.add((provider, pm))
                        break
                    if "429" in s or "rate" in low or any(c in s for c in ("500", "502", "503", "504")):
                        fails += 1
                        if fails > 40:
                            self.dead.add((provider, pm))
                            break
                        m = re.search(r"try again in ([\d.]+)(ms|s)", s)
                        wait = (float(m.group(1)) / (1000 if m.group(2) == "ms" else 1) + 0.5) if m else min(60, 5 * fails)
                        print(f"router: retry {fails} {provider}/{pm} in {wait:.1f}s", file=sys.stderr, flush=True)
                        time.sleep(wait)
                        continue
                    raise
        raise DayCap(f"{self.model}: every route is exhausted")
