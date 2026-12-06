"""Laws 2, 4 & 10 — Self-Deleting Scaffolding.

Once a task signature has at least ``min_occurrences`` verified LLM trajectories,
a synthesizer proposes a pure Python ``execute_skill(payload) -> dict``. The
candidate is quarantined until it passes, in order:

1. the AST sandbox (``cortex.verifier``) — no imports, I/O, dunders or dynamic eval;
2. 100% replay of every recorded trace (exact output match);
3. a determinism check (two runs on deep copies give identical results and the
   input payload is not mutated).

Only then is it promoted to the O(1) registry and its prompt chain deprecated.
"""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from pydantic import BaseModel, Field

from cortex.verifier import (
    NeuroSymbolicVerifier,
    ProposedAction,
    SandboxViolation,
    load_pure_function,
)

ENTRYPOINT = "execute_skill"


class VerifiedTrace(BaseModel):
    trace_id: str
    task_signature: str
    input_payload: dict[str, Any]
    expected_output: dict[str, Any]
    tokens_burned: int = Field(ge=0)


class CodeSynthesizer(Protocol):
    async def synthesize_python_skill(
        self, task_signature: str, examples: list[VerifiedTrace]
    ) -> str: ...


class SkillStatus(StrEnum):
    QUARANTINED = "quarantined"
    PROMOTED = "promoted"
    REJECTED = "rejected"


@dataclass
class CompiledSkill:
    skill_id: str
    task_signature: str
    source_code: str
    fn: Callable[[dict[str, Any]], dict[str, Any]]
    avg_tokens_saved_per_call: float
    status: SkillStatus = SkillStatus.PROMOTED
    invocations: int = 0

    def __call__(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.invocations += 1
        return self.fn(copy.deepcopy(payload))

    @property
    def tokens_saved(self) -> float:
        return self.invocations * self.avg_tokens_saved_per_call


@dataclass
class PromotionReport:
    promoted: bool
    skill_id: str
    reason: str
    compiled_skill: CompiledSkill | None = None
    replay_passed: int = 0
    replay_total: int = 0


@dataclass
class _Quarantine:
    attempts: list[PromotionReport] = field(default_factory=list)


class SkillCompiler:
    def __init__(
        self,
        synthesizer: CodeSynthesizer,
        verifier: NeuroSymbolicVerifier,
        min_occurrences: int = 3,
    ) -> None:
        if min_occurrences < 1:
            raise ValueError("min_occurrences must be >= 1")
        self.synthesizer = synthesizer
        self.verifier = verifier
        self.min_occurrences = min_occurrences
        self._traces: dict[str, list[VerifiedTrace]] = {}
        self._registry: dict[str, CompiledSkill] = {}
        self._quarantine: dict[str, _Quarantine] = {}
        self.deprecated_prompt_chains: set[str] = set()

    # -- trace intake ---------------------------------------------------------
    def record_verified_trace(self, trace: VerifiedTrace) -> bool:
        """Returns True when the signature has become eligible for compilation."""
        if trace.task_signature in self._registry:
            return False
        bucket = self._traces.setdefault(trace.task_signature, [])
        if any(t.trace_id == trace.trace_id for t in bucket):
            return len(bucket) >= self.min_occurrences
        bucket.append(trace)
        return len(bucket) >= self.min_occurrences

    def trace_count(self, task_signature: str) -> int:
        return len(self._traces.get(task_signature, []))

    # -- lookup (router tier 1) -------------------------------------------------
    def lookup_compiled_skill(self, task_signature: str) -> CompiledSkill | None:
        return self._registry.get(task_signature)

    def quarantine_attempts(self, task_signature: str) -> list[PromotionReport]:
        q = self._quarantine.get(task_signature)
        return list(q.attempts) if q else []

    # -- compile ------------------------------------------------------------
    def _reject(self, sig: str, report: PromotionReport) -> PromotionReport:
        self._quarantine.setdefault(sig, _Quarantine()).attempts.append(report)
        return report

    async def compile_and_promote(self, task_signature: str) -> PromotionReport:
        traces = list(self._traces.get(task_signature, []))
        if task_signature in self._registry:
            return PromotionReport(
                False, self._registry[task_signature].skill_id, "Already compiled."
            )
        if len(traces) < self.min_occurrences:
            return PromotionReport(
                False, "", f"Insufficient traces ({len(traces)}/{self.min_occurrences})."
            )

        code = await self.synthesizer.synthesize_python_skill(task_signature, traces)
        digest = hashlib.blake2b(code.encode(), digest_size=6).hexdigest()
        sid = f"skill_{task_signature}_{digest}"

        ast_res = await self.verifier.verify(
            ProposedAction(
                action_id=sid,
                domain="code_patch",
                payload={"code": code},
                rationale="Law 4 auto-compile",
            )
        )
        if not ast_res.passed:
            return self._reject(
                task_signature,
                PromotionReport(False, sid, f"Law 10 AST gate: {ast_res.proof_or_error}"),
            )
        try:
            fn = load_pure_function(code, ENTRYPOINT)
        except SandboxViolation as exc:
            return self._reject(task_signature, PromotionReport(False, sid, f"Load failed: {exc}"))

        passed = 0
        for tr in traces:
            original = copy.deepcopy(tr.input_payload)
            try:
                arg = copy.deepcopy(tr.input_payload)
                out1 = fn(arg)
                out2 = fn(copy.deepcopy(tr.input_payload))
            except Exception as exc:  # quarantine must survive arbitrary skill failures
                return self._reject(
                    task_signature,
                    PromotionReport(
                        False,
                        sid,
                        f"Replay crash on {tr.trace_id}: {exc!r}",
                        None,
                        passed,
                        len(traces),
                    ),
                )
            if out1 != tr.expected_output:
                return self._reject(
                    task_signature,
                    PromotionReport(
                        False, sid, f"Replay mismatch on {tr.trace_id}", None, passed, len(traces)
                    ),
                )
            if out1 != out2 or arg != original:
                return self._reject(
                    task_signature,
                    PromotionReport(
                        False,
                        sid,
                        f"Non-deterministic or impure on {tr.trace_id}",
                        None,
                        passed,
                        len(traces),
                    ),
                )
            passed += 1

        avg_saved = sum(t.tokens_burned for t in traces) / len(traces)
        skill = CompiledSkill(sid, task_signature, code, fn, avg_saved)
        self._registry[task_signature] = skill
        self._traces.pop(task_signature, None)
        self.deprecated_prompt_chains.add(task_signature)
        return PromotionReport(
            True, sid, "Promoted to O(1); prompt chain deprecated.", skill, passed, len(traces)
        )
