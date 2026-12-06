"""Law 6 — Bounded Map-Reduce (with Law 11 verification gating).

Fork ``k`` workers with per-worker timeouts, drop anything the symbolic verifier
rejects or that overran its token budget, deduplicate by payload hash, vote by
cluster size, and emit exactly one compressed diff against the base state.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from typing import Any, Protocol

from pydantic import BaseModel, Field

from cortex.verifier import NeuroSymbolicVerifier, ProposedAction, VerificationResult

MAX_PARALLEL_WORKERS = 16


class TaskSpec(BaseModel):
    task_id: str
    objective: str
    context_digest: str
    base_state: dict[str, Any] = Field(default_factory=dict)
    max_worker_tokens: int = Field(default=2048, gt=0, le=8192)
    timeout_seconds: float = Field(default=15.0, gt=0.0, le=60.0)


class WorkerTrajectory(BaseModel):
    worker_id: int
    proposed_action: ProposedAction
    tokens_used: int = Field(..., ge=0)
    confidence: float = Field(..., ge=0.0, le=1.0)


class VerifiedSynthesis(BaseModel):
    task_id: str
    selected_action: ProposedAction
    merged_diff: dict[str, Any]
    payload_hash: str
    consensus_count: int
    total_candidates_evaluated: int
    total_valid_candidates: int
    timed_out_workers: int
    failed_workers: int
    verification_proof: str
    total_tokens_burned: int


class AllCandidatesRejected(RuntimeError):
    """No worker produced a verifiable trajectory."""


class WorkerRunner(Protocol):
    async def run_branch(self, task: TaskSpec, seed: int) -> WorkerTrajectory: ...


def payload_fingerprint(action: ProposedAction) -> str:
    raw = json.dumps(
        {"domain": action.domain, "payload": action.payload},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.blake2b(raw.encode("utf-8"), digest_size=16).hexdigest()


def compress_diff(base: dict[str, Any], proposed: dict[str, Any]) -> dict[str, Any]:
    """Only keys whose values change; removed keys map to ``None`` under ``__deleted__``."""
    diff: dict[str, Any] = {k: v for k, v in proposed.items() if base.get(k, object()) != v}
    deleted = sorted(k for k in base if k not in proposed)
    if deleted:
        diff["__deleted__"] = deleted
    return diff


class BoundedMapReduceOrchestrator:
    def __init__(self, runner: WorkerRunner, verifier: NeuroSymbolicVerifier) -> None:
        self.runner = runner
        self.verifier = verifier

    async def _run_one(self, task: TaskSpec, seed: int) -> WorkerTrajectory:
        return await asyncio.wait_for(
            self.runner.run_branch(task, seed), timeout=task.timeout_seconds
        )

    async def execute(self, task: TaskSpec, k: int = 4) -> VerifiedSynthesis:
        if not 1 <= k <= MAX_PARALLEL_WORKERS:
            raise ValueError(f"k must be within 1..{MAX_PARALLEL_WORKERS}, got {k}")
        raw = await asyncio.gather(
            *(self._run_one(task, seed) for seed in range(k)), return_exceptions=True
        )
        trajs = [r for r in raw if isinstance(r, WorkerTrajectory)]
        timed_out = sum(1 for r in raw if isinstance(r, TimeoutError))
        failed = len(raw) - len(trajs) - timed_out
        tokens = sum(t.tokens_used for t in trajs)

        within_budget = [t for t in trajs if t.tokens_used <= task.max_worker_tokens]
        verdicts: list[VerificationResult] = list(
            await asyncio.gather(*(self.verifier.verify(t.proposed_action) for t in within_budget))
        )
        valid = [(t, v) for t, v in zip(within_budget, verdicts, strict=True) if v.passed]
        if not valid:
            raise AllCandidatesRejected(
                f"{task.task_id}: {len(trajs)} candidates, 0 passed verification "
                f"({timed_out} timed out, {failed} failed)"
            )

        clusters: dict[str, list[tuple[WorkerTrajectory, VerificationResult]]] = {}
        for t, v in valid:
            clusters.setdefault(payload_fingerprint(t.proposed_action), []).append((t, v))
        # Largest cluster wins; ties broken by best confidence, then by hash for determinism.
        win_hash, win_group = max(
            clusters.items(),
            key=lambda kv: (len(kv[1]), max(x[0].confidence for x in kv[1]), kv[0]),
        )
        best_t, best_v = max(win_group, key=lambda x: (x[0].confidence, -x[0].worker_id))
        return VerifiedSynthesis(
            task_id=task.task_id,
            selected_action=best_t.proposed_action,
            merged_diff=compress_diff(task.base_state, best_t.proposed_action.payload),
            payload_hash=win_hash,
            consensus_count=len(win_group),
            total_candidates_evaluated=len(trajs),
            total_valid_candidates=len(valid),
            timed_out_workers=timed_out,
            failed_workers=failed,
            verification_proof=best_v.proof_or_error,
            total_tokens_burned=tokens,
        )
