"""Law 3 — Multi-Stage State Compression.

Phase 1  ``WorkingBuffer``      raw turns of the active episode.
Phase 2  ``EpisodeDiff``        a typed, compressed record of what changed and why.
Phase 3  ``ProceduralMemory``   hybrid BM25 + vector index over episode diffs.

Retrieval is budgeted 1:1 against the active reasoning budget: the tokens injected
from memory never exceed the tokens reserved for reasoning on the current step.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from cortex.router import cosine, hashed_embedding, tokenize


def estimate_tokens(text: str) -> int:
    """~4 characters per token; deterministic and dependency-free."""
    return max(1, (len(text) + 3) // 4)


class Turn(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_name: str | None = None
    state_patch: dict[str, Any] = Field(default_factory=dict)


class EpisodeDiff(BaseModel):
    episode_id: str
    goal: str
    tools_used: list[str]
    state_delta: dict[str, Any]
    outcome: Literal["success", "failure", "aborted"]
    lesson: str
    source_tokens: int = Field(ge=0)
    compressed_tokens: int = Field(ge=0)

    def as_text(self) -> str:
        delta = ", ".join(f"{k}={v}" for k, v in sorted(self.state_delta.items()))
        return (
            f"[{self.outcome}] goal: {self.goal} | tools: {', '.join(self.tools_used)} "
            f"| delta: {delta} | lesson: {self.lesson}"
        )

    @property
    def compression_ratio(self) -> float:
        return self.source_tokens / max(1, self.compressed_tokens)


class WorkingBuffer:
    """Phase 1: raw turns, bounded by a token ceiling (oldest turns spill first)."""

    def __init__(self, max_tokens: int = 8_192) -> None:
        self.max_tokens = max_tokens
        self.turns: list[Turn] = []
        self.spilled: list[Turn] = []

    def append(self, turn: Turn) -> None:
        self.turns.append(turn)
        while self.token_count > self.max_tokens and len(self.turns) > 1:
            self.spilled.append(self.turns.pop(0))

    @property
    def token_count(self) -> int:
        return sum(estimate_tokens(t.content) for t in self.turns)


class EpisodeCompressor:
    """Phase 2: folds a buffer of turns into a single typed ``EpisodeDiff``."""

    @staticmethod
    def compress(
        episode_id: str,
        goal: str,
        turns: Sequence[Turn],
        outcome: Literal["success", "failure", "aborted"],
        lesson: str,
    ) -> EpisodeDiff:
        delta: dict[str, Any] = {}
        for t in turns:
            delta.update(t.state_patch)
        tools = list(dict.fromkeys(t.tool_name for t in turns if t.tool_name))
        src = sum(estimate_tokens(t.content) for t in turns)
        diff = EpisodeDiff(
            episode_id=episode_id,
            goal=goal,
            tools_used=tools,
            state_delta=delta,
            outcome=outcome,
            lesson=lesson,
            source_tokens=src,
            compressed_tokens=0,
        )
        diff.compressed_tokens = estimate_tokens(diff.as_text())
        return diff


class RetrievedMemory(BaseModel):
    episode: EpisodeDiff
    score: float
    tokens: int


class ProceduralMemory:
    """Phase 3: hybrid lexical (BM25) + semantic (cosine) index over episode diffs."""

    def __init__(
        self,
        alpha: float = 0.5,
        k1: float = 1.5,
        b: float = 0.75,
        embed: Callable[[str], list[float]] = hashed_embedding,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.alpha, self.k1, self.b, self.embed = alpha, k1, b, embed
        self._docs: list[EpisodeDiff] = []
        self._tfs: list[Counter[str]] = []
        self._lens: list[int] = []
        self._vecs: list[list[float]] = []
        self._df: Counter[str] = Counter()

    def __len__(self) -> int:
        return len(self._docs)

    def add(self, episode: EpisodeDiff) -> None:
        text = episode.as_text()
        toks = tokenize(text)
        tf = Counter(toks)
        self._docs.append(episode)
        self._tfs.append(tf)
        self._lens.append(len(toks))
        self._vecs.append(self.embed(text))
        self._df.update(tf.keys())

    def _bm25(self, query: list[str]) -> list[float]:
        n = len(self._docs)
        avgdl = sum(self._lens) / n if n else 0.0
        scores = []
        for tf, dl in zip(self._tfs, self._lens, strict=True):
            s = 0.0
            for q in query:
                f = tf.get(q, 0)
                if not f:
                    continue
                idf = math.log(1 + (n - self._df[q] + 0.5) / (self._df[q] + 0.5))
                s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / avgdl))
            scores.append(s)
        return scores

    def search(self, query: str, top_k: int = 5) -> list[tuple[EpisodeDiff, float]]:
        if not self._docs:
            return []
        lex = self._bm25(tokenize(query))
        mx = max(lex) or 1.0
        qv = self.embed(query)
        scored = [
            (doc, self.alpha * (lx / mx) + (1 - self.alpha) * max(0.0, cosine(qv, v)))
            for doc, lx, v in zip(self._docs, lex, self._vecs, strict=True)
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [x for x in scored[:top_k] if x[1] > 0.0]

    def retrieve_within_budget(
        self, query: str, reasoning_budget_tokens: int, top_k: int = 10
    ) -> list[RetrievedMemory]:
        """Greedy fill by score, never exceeding the 1:1 reasoning budget."""
        out: list[RetrievedMemory] = []
        used = 0
        for doc, score in self.search(query, top_k):
            cost = doc.compressed_tokens
            if used + cost > reasoning_budget_tokens:
                continue
            out.append(RetrievedMemory(episode=doc, score=score, tokens=cost))
            used += cost
        return out


class ThreePhaseMemory:
    """Convenience facade wiring the three phases together."""

    def __init__(self, buffer_tokens: int = 8_192) -> None:
        self.buffer = WorkingBuffer(buffer_tokens)
        self.procedural = ProceduralMemory()

    def observe(self, turn: Turn) -> None:
        self.buffer.append(turn)

    def close_episode(
        self,
        episode_id: str,
        goal: str,
        outcome: Literal["success", "failure", "aborted"],
        lesson: str,
    ) -> EpisodeDiff:
        turns = self.buffer.spilled + self.buffer.turns
        diff = EpisodeCompressor.compress(episode_id, goal, turns, outcome, lesson)
        self.procedural.add(diff)
        self.buffer = WorkingBuffer(self.buffer.max_tokens)
        return diff

    def recall(self, query: str, reasoning_budget_tokens: int) -> list[RetrievedMemory]:
        return self.procedural.retrieve_within_budget(query, reasoning_budget_tokens)
