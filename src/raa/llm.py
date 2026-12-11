"""LLM client abstraction with a deterministic offline mock.

All clients return a raw JSON string. `parse_llm_json` turns that into a
dict, tolerating code fences and trailing commentary.

The MockLLM is *task-injected*: prompts embed `[task=<id>]` and the mock
looks the task up to produce its competent plan and self-reported
uncertainty signals. This makes offline evaluation fully reproducible.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from raa.types import TaskSpec


# ---------------------------------------------------------------------------
# Auto-load .env if present (simple key=value parser, no extra deps)
# ---------------------------------------------------------------------------
def _load_dotenv() -> None:
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.exists():
        return
    with env_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v

_load_dotenv()


class LLMError(RuntimeError):
    pass


def parse_llm_json(text: str) -> dict[str, Any]:
    """Parse JSON out of an LLM reply, tolerating code fences / prose."""
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        text = m.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise LLMError(f"could not parse LLM JSON: {e}: {text[:200]!r}") from e
    if not isinstance(obj, dict):
        raise LLMError("LLM JSON must be an object")
    return obj


@dataclass
class LLMStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    failures: int = 0

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMClient:
    """All clients return raw JSON strings; failures raise LLMError."""

    def complete_json(self, system: str, user: str) -> str:
        raise NotImplementedError

    def healthcheck(self) -> bool:
        return True


class MockLLM(LLMClient):
    """Deterministic scripted planner driven by injected task specs."""

    def __init__(self, tasks: dict[str, "TaskSpec"] | None = None,
                 seed: int = 0, oracle: bool = False) -> None:
        self.tasks = tasks or {}
        self.seed = seed
        # oracle=True feeds task labels to the planner output (N3 upper bound);
        # the default planner reports only a plan, never ambiguity/gap/missing.
        self.oracle = oracle
        self.stats = LLMStats()

    def complete_json(self, system: str, user: str) -> str:
        self.stats.calls += 1
        self.stats.prompt_tokens += (len(system) + len(user)) // 4
        task = self._task_from_prompt(user)
        resp: dict[str, Any] = {
            "plan": [
                {"note": "inspect the workspace"},
                {"note": "perform the requested operation"},
            ],
        }
        if task is not None:
            resp["plan"] = task.plan or resp["plan"]
            if self.oracle:
                resp["ambiguity"] = task.ambiguity
                resp["capability_gap"] = task.capability_gap
                resp["missing"] = list(task.ambiguity_missing)
                resp["ambiguity_reason"] = task.ambiguity_reason
        self.stats.completion_tokens += 120
        return json.dumps(resp)

    def _task_from_prompt(self, user: str) -> "TaskSpec | None":
        m = re.search(r"\[task=(\S+?)\]", user)
        if not m:
            return None
        return self.tasks.get(m.group(1))


class AnthropicLLM(LLMClient):
    def __init__(self, model: str = "claude-sonnet-4-20250514",
                 api_key_env: str = "ANTHROPIC_API_KEY") -> None:
        import anthropic  # optional dependency

        key = os.environ.get(api_key_env)
        if not key:
            raise LLMError(f"set {api_key_env} or use provider=mock")
        self._client = anthropic.Anthropic(api_key=key)
        self.model = model
        self.stats = LLMStats()

    def complete_json(self, system: str, user: str) -> str:
        self.stats.calls += 1
        try:
            msg = self._client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
        except Exception as e:  # network/API failure
            self.stats.failures += 1
            raise LLMError(f"anthropic call failed: {e}") from e
        self.stats.prompt_tokens += msg.usage.input_tokens
        self.stats.completion_tokens += msg.usage.output_tokens
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


class OpenAILLM(LLMClient):
    def __init__(self, model: str = "gpt-4o",
                 api_key_env: str = "OPENAI_API_KEY") -> None:
        import openai  # optional dependency

        key = os.environ.get(api_key_env)
        if not key:
            raise LLMError(f"set {api_key_env} or use provider=mock")
        self._client = openai.OpenAI(api_key=key)
        self.model = model
        self.stats = LLMStats()

    def complete_json(self, system: str, user: str) -> str:
        self.stats.calls += 1
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
        except Exception as e:
            self.stats.failures += 1
            raise LLMError(f"openai call failed: {e}") from e
        self.stats.prompt_tokens += resp.usage.prompt_tokens
        self.stats.completion_tokens += resp.usage.completion_tokens
        return resp.choices[0].message.content or ""


class GeminiLLM(LLMClient):
    """Google Gemini planner via google-generativeai SDK.

    Free tier limits: 15 RPM, 1M TPM, 1500 RPD for gemini-1.5-flash.
    Rate-limiting (4s inter-call delay) is enforced by the demo runner.
    """

    DEFAULT_MODEL = "models/gemini-3.5-flash-lite"   # free-tier: fast & cheap

    def __init__(self, model: str | None = None,
                 api_key_env: str = "GEMINI_API_KEY", max_output_tokens: int = 1024,
                 temperature: float = 0.2) -> None:
        import google.generativeai as genai  # optional dependency

        key = os.environ.get(api_key_env)
        if not key:
            raise LLMError(
                f"set {api_key_env} in .env or environment, or use provider=mock"
            )
        genai.configure(api_key=key)
        self.model_name = model or self.DEFAULT_MODEL
        self._genai = genai
        self._model = genai.GenerativeModel(
            model_name=self.model_name,
            generation_config=genai.types.GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            ),
        )
        self.stats = LLMStats()

    def complete_json(self, system: str, user: str) -> str:
        """Gemini single-turn: prepend system prompt, return text."""
        self.stats.calls += 1
        combined = f"{system}\n\n---\n\n{user}"
        try:
            resp = self._model.generate_content(combined)
        except Exception as e:
            self.stats.failures += 1
            raise LLMError(f"gemini call failed: {e}") from e

        try:
            um = resp.usage_metadata
            self.stats.prompt_tokens     += um.prompt_token_count or 0
            self.stats.completion_tokens += um.candidates_token_count or 0
        except Exception:
            self.stats.prompt_tokens     += len(combined) // 4
            self.stats.completion_tokens += 120

        parts = resp.candidates[0].content.parts if resp.candidates else []
        if "gemma" in self.model_name and len(parts) > 1:
            return parts[-1].text  # Gemma 4 returns its reasoning as earlier parts; the answer is the last part
        return resp.text

    def healthcheck(self) -> bool:
        try:
            r = self._model.generate_content('Reply with only: {"ok": true}')
            return bool(r.text)
        except Exception:
            return False


def make_llm(cfg: dict, tasks: dict[str, "TaskSpec"] | None = None):
    provider = cfg.get("provider", "mock")
    if provider == "mock":
        return MockLLM(tasks=tasks, seed=cfg.get("seed", 0),
                       oracle=bool(cfg.get("oracle", False)))
    if provider == "anthropic":
        return AnthropicLLM(
            model=cfg.get("anthropic_model", "claude-sonnet-4-20250514"),
            api_key_env=cfg.get("api_key_env", "ANTHROPIC_API_KEY"))
    if provider == "openai":
        return OpenAILLM(model=cfg.get("openai_model", "gpt-4o"),
                         api_key_env=cfg.get("api_key_env", "OPENAI_API_KEY"))
    if provider == "gemini":
        return GeminiLLM(
            model=cfg.get("gemini_model", GeminiLLM.DEFAULT_MODEL),
            api_key_env=cfg.get("api_key_env", "GEMINI_API_KEY"))
    raise LLMError(f"unknown LLM provider: {provider}")
