"""Laws 2, 7 & 14 — Structural Leverage routing and Stigmergic coordination.

``CascadeRouter`` resolves each request through the cheapest tier that can answer:

    1. O(1) compiled skill (deterministic Python from ``compiler.skill_compiler``)
    2. Semantic vector cache (cosine similarity over a hashed embedding)
    3. System-1 (small ~8B model) for low-complexity work, if its output validates
    4. System-2 (MoE) for everything else, and as escalation from System-1

Every turn may bind at most ``MAX_TOOL_SLOTS`` (8) MCP tools.

``StigmergicBlackboard`` is a shared typed key/value board guarded by optimistic
ETag compare-and-swap, so workers coordinate through the environment rather than
an O(N^2) chat.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Generic, Protocol, TypeVar

from pydantic import BaseModel, Field

MAX_TOOL_SLOTS = 8


class Tier(StrEnum):
    COMPILED = "compiled"
    SEMANTIC_CACHE = "semantic_cache"
    SYSTEM1 = "system1_8b"
    SYSTEM2 = "system2_moe"


class ToolSlotCapExceeded(ValueError):
    """Law 2: more than 8 tools requested for a single turn."""


class RouteRequest(BaseModel):
    task_signature: str
    prompt: str
    payload: dict[str, Any] = Field(default_factory=dict)
    tools: list[str] = Field(default_factory=list)
    complexity: float = Field(default=0.5, ge=0.0, le=1.0)


@dataclass(frozen=True)
class RouteResult:
    tier: Tier
    output: Any
    tools_bound: tuple[str, ...]
    escalated: bool = False
    cache_similarity: float | None = None


class ModelBackend(Protocol):
    async def generate(self, prompt: str, tools: Sequence[str]) -> str: ...


class SkillLookup(Protocol):
    def __call__(
        self, task_signature: str
    ) -> Callable[[dict[str, Any]], dict[str, Any]] | None: ...


# ---------------------------------------------------------------------------
# Embeddings + semantic cache
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def hashed_embedding(text: str, dim: int = 256) -> list[float]:
    """Deterministic feature-hashing embedding (unit-normalised). Swap for a real model."""
    vec = [0.0] * dim
    for tok in tokenize(text):
        h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big")
        vec[h % dim] += 1.0 if (h >> 63) & 1 else -1.0
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else vec


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


class SemanticCache:
    def __init__(
        self,
        threshold: float = 0.92,
        embed: Callable[[str], list[float]] = hashed_embedding,
        max_entries: int = 4096,
    ) -> None:
        self.threshold = threshold
        self.embed = embed
        self.max_entries = max_entries
        self._entries: list[tuple[list[float], str, Any]] = []

    def lookup(self, task_signature: str, prompt: str) -> tuple[Any, float] | None:
        q = self.embed(prompt)
        best: tuple[Any, float] | None = None
        for vec, sig, out in self._entries:
            if sig != task_signature:
                continue
            sim = cosine(q, vec)
            if sim >= self.threshold and (best is None or sim > best[1]):
                best = (out, sim)
        return best

    def store(self, task_signature: str, prompt: str, output: Any) -> None:
        if len(self._entries) >= self.max_entries:
            self._entries.pop(0)
        self._entries.append((self.embed(prompt), task_signature, output))

    def __len__(self) -> int:
        return len(self._entries)


# ---------------------------------------------------------------------------
# Cascade router
# ---------------------------------------------------------------------------


class CascadeRouter:
    def __init__(
        self,
        system1: ModelBackend,
        system2: ModelBackend,
        *,
        skill_lookup: SkillLookup | None = None,
        cache: SemanticCache | None = None,
        system1_max_complexity: float = 0.4,
        validator: Callable[[RouteRequest, str], Awaitable[bool]] | None = None,
    ) -> None:
        self.system1 = system1
        self.system2 = system2
        self.skill_lookup = skill_lookup
        self.cache = cache if cache is not None else SemanticCache()
        self.system1_max_complexity = system1_max_complexity
        self.validator = validator
        self._compiled: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}
        self.tier_counts: dict[Tier, int] = {t: 0 for t in Tier}

    def register_compiled(
        self, task_signature: str, fn: Callable[[dict[str, Any]], dict[str, Any]]
    ) -> None:
        self._compiled[task_signature] = fn

    @staticmethod
    def bind_tools(tools: Sequence[str]) -> tuple[str, ...]:
        unique = tuple(dict.fromkeys(tools))
        if len(unique) > MAX_TOOL_SLOTS:
            raise ToolSlotCapExceeded(
                f"Law 2: {len(unique)} tools requested; cap is {MAX_TOOL_SLOTS} per turn"
            )
        return unique

    def _compiled_for(self, sig: str) -> Callable[[dict[str, Any]], dict[str, Any]] | None:
        fn = self._compiled.get(sig)
        if fn is None and self.skill_lookup is not None:
            fn = self.skill_lookup(sig)
        return fn

    def _done(self, result: RouteResult) -> RouteResult:
        self.tier_counts[result.tier] += 1
        return result

    async def route(self, req: RouteRequest) -> RouteResult:
        tools = self.bind_tools(req.tools)

        fn = self._compiled_for(req.task_signature)
        if fn is not None:
            return self._done(RouteResult(Tier.COMPILED, fn(dict(req.payload)), tools))

        hit = self.cache.lookup(req.task_signature, req.prompt)
        if hit is not None:
            return self._done(
                RouteResult(Tier.SEMANTIC_CACHE, hit[0], tools, cache_similarity=hit[1])
            )

        escalated = False
        if req.complexity <= self.system1_max_complexity:
            out = await self.system1.generate(req.prompt, tools)
            if self.validator is None or await self.validator(req, out):
                self.cache.store(req.task_signature, req.prompt, out)
                return self._done(RouteResult(Tier.SYSTEM1, out, tools))
            escalated = True

        out = await self.system2.generate(req.prompt, tools)
        self.cache.store(req.task_signature, req.prompt, out)
        return self._done(RouteResult(Tier.SYSTEM2, out, tools, escalated=escalated))


# ---------------------------------------------------------------------------
# Stigmergic blackboard (Law 14)
# ---------------------------------------------------------------------------

M = TypeVar("M", bound=BaseModel)


class ETagConflict(RuntimeError):
    def __init__(self, key: str, expected: str | None, actual: str | None) -> None:
        super().__init__(f"ETag conflict on '{key}': expected {expected}, found {actual}")
        self.key = key
        self.expected = expected
        self.actual = actual


@dataclass(frozen=True)
class BoardEntry(Generic[M]):
    value: M
    etag: str
    version: int
    writer: str


class StigmergicBlackboard(Generic[M]):
    """Typed shared board. Writes must present the current ETag (``None`` to create)."""

    def __init__(self, model: type[M]) -> None:
        self.model = model
        self._lock = threading.Lock()
        self._entries: dict[str, BoardEntry[M]] = {}

    @staticmethod
    def _etag(key: str, version: int, value: BaseModel) -> str:
        raw = json.dumps(
            {"k": key, "v": version, "d": value.model_dump(mode="json")},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.blake2b(raw.encode(), digest_size=12).hexdigest()

    def read(self, key: str) -> BoardEntry[M] | None:
        with self._lock:
            return self._entries.get(key)

    def compare_and_swap(self, key: str, value: M, if_match: str | None, writer: str) -> str:
        validated = self.model.model_validate(value.model_dump())
        with self._lock:
            cur = self._entries.get(key)
            actual = cur.etag if cur else None
            if actual != if_match:
                raise ETagConflict(key, if_match, actual)
            version = (cur.version + 1) if cur else 1
            etag = self._etag(key, version, validated)
            self._entries[key] = BoardEntry(validated, etag, version, writer)
            return etag

    def update(self, key: str, fn: Callable[[M | None], M], writer: str, retries: int = 8) -> str:
        """Read-modify-write with optimistic retry on conflict."""
        for _ in range(retries):
            cur = self.read(key)
            try:
                return self.compare_and_swap(
                    key, fn(cur.value if cur else None), cur.etag if cur else None, writer
                )
            except ETagConflict:
                continue
        raise ETagConflict(key, None, "retries exhausted")

    def snapshot(self) -> dict[str, M]:
        with self._lock:
            return {k: e.value for k, e in self._entries.items()}
