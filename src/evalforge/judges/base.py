"""LLM-as-a-Judge providers with local SQLite disk caching and offline fallback."""

from __future__ import annotations

import abc
import hashlib
import json
import os
import sqlite3
from pathlib import Path

import httpx
from pydantic import BaseModel, Field


class JudgeVerdict(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    reason: str


class BaseJudgeModel(abc.ABC):
    @property
    @abc.abstractmethod
    def model_name(self) -> str: ...

    @abc.abstractmethod
    async def a_judge(self, prompt: str) -> JudgeVerdict: ...


class _JudgeDiskCache:
    def __init__(self, db_path: str | Path = ".evalforge/judge_cache.sqlite3") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS judge_cache (
                    cache_key TEXT PRIMARY KEY,
                    score REAL NOT NULL,
                    reason TEXT NOT NULL
                )
                """
            )

    def get(self, key: str) -> JudgeVerdict | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT score, reason FROM judge_cache WHERE cache_key = ?", (key,)).fetchone()
        if row is None:
            return None
        return JudgeVerdict(score=float(row[0]), reason=str(row[1]))

    def set(self, key: str, verdict: JudgeVerdict) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO judge_cache (cache_key, score, reason) VALUES (?, ?, ?)",
                (key, verdict.score, verdict.reason),
            )


class OpenAICompatibleJudge(BaseJudgeModel):
    """Judge supporting OpenAI, DeepSeek, Qwen, vLLM, Ollama, or any `/chat/completions` endpoint."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        cache_enabled: bool = True,
        cache_path: str | Path = ".evalforge/judge_cache.sqlite3",
    ) -> None:
        self._model = model or os.getenv("EVALFORGE_JUDGE_MODEL", "gpt-4o-mini")
        self._api_key = api_key or os.getenv("EVALFORGE_API_KEY", "")
        self._base_url = (base_url or os.getenv("EVALFORGE_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self._cache = _JudgeDiskCache(cache_path) if cache_enabled else None

    @property
    def model_name(self) -> str:
        return self._model

    def _cache_key(self, prompt: str) -> str:
        raw = f"{self._base_url}|{self._model}|{prompt}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    async def a_judge(self, prompt: str) -> JudgeVerdict:
        key = self._cache_key(prompt)
        if self._cache is not None and (cached := self._cache.get(key)) is not None:
            return cached

        if not self._api_key:
            raise RuntimeError(
                "EVALFORGE_API_KEY is not set. Set EVALFORGE_API_KEY or pass RuleBasedJudge for offline runs."
            )

        system_msg = (
            "You are an impartial AI Agent Evaluation Judge. "
            'Return strict JSON with keys: {"score": <float between 0.0 and 1.0>, "reason": "<concise explanation>"}.'
        )
        payload = {
            "model": self._model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{self._base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        verdict = JudgeVerdict(
            score=max(0.0, min(1.0, float(parsed.get("score", 0.0)))),
            reason=str(parsed.get("reason", "")),
        )
        if self._cache is not None:
            self._cache.set(key, verdict)
        return verdict


class RuleBasedJudge(BaseJudgeModel):
    """Zero-cost deterministic fallback judge for CI unit testing without external API keys."""

    @property
    def model_name(self) -> str:
        return "rule-based-offline-judge"

    async def a_judge(self, prompt: str) -> JudgeVerdict:
        lower = prompt.lower()
        if "expected output:" in lower and "actual output:" in lower:
            _, after_exp = lower.split("expected output:", 1)
            exp_part, act_part = after_exp.split("actual output:", 1)
            expected = exp_part.split("\n", 1)[0].strip()
            actual = act_part.strip()
            if expected and expected in actual:
                return JudgeVerdict(
                    score=1.0,
                    reason=f"Actual output contains expected answer '{expected}'.",
                )
            exp_tokens = {tok for tok in expected.replace(",", " ").split() if len(tok) > 1}
            if exp_tokens:
                matched = sum(1 for tok in exp_tokens if tok in actual)
                ratio = round(matched / len(exp_tokens), 4)
                return JudgeVerdict(
                    score=ratio,
                    reason=f"Matched {matched}/{len(exp_tokens)} expected key tokens.",
                )
        return JudgeVerdict(score=0.5, reason="Offline heuristic judge fallback.")
