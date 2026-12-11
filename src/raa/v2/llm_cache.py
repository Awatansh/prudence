"""Request-hash disk cache around any LLMClient (NF: reruns are free, every call is traceable).

Key = sha256(model, temperature, seed, system, user). Each entry stores the response plus model id,
date and temperature. Keys and API credentials never enter the key or the entry.
shortcut: seed/temperature are recorded, not forwarded; GeminiLLM fixes temperature 0.2 and has no
seed option. Upgrade when a provider exposes them.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from raa.llm import LLMClient

CACHE_DIR = Path(__file__).resolve().parents[3] / "results" / "v2" / "cache"


class CachedLLM(LLMClient):
    def __init__(self, inner: LLMClient, model: str, temperature: float = 0.2, seed: int = 0,
                 cache_dir: Path | str = CACHE_DIR, offline: bool = False):
        self.inner, self.model, self.temperature, self.seed = inner, model, temperature, seed
        self.dir, self.offline = Path(cache_dir), offline  # offline: a miss raises instead of calling the model
        self.dir.mkdir(parents=True, exist_ok=True)
        self.hits = self.misses = 0

    def key(self, system: str, user: str) -> str:
        blob = json.dumps([self.model, self.temperature, self.seed, system, user], ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def complete_json(self, system: str, user: str) -> str:
        path = self.dir / f"{self.key(system, user)}.json"
        if path.exists():
            self.hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["response"]
        if self.offline:
            raise KeyError(f"cache miss in offline mode: {path.name}")
        self.misses += 1
        resp = self.inner.complete_json(system, user)
        route = getattr(self.inner, "last_route", None)  # (provider, provider model id) when a router served the call
        entry = {"response": resp, "model": self.model, "route": list(route) if route else None, "temperature": self.temperature, "seed": self.seed,
                 "date": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)  # atomic: a crash never leaves a half-written entry
        return resp

    def healthcheck(self) -> bool:
        return self.inner.healthcheck()
