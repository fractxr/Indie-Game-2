"""Law 9 — Escaping Local Optima via Architectural Forking.

The generalist base model is a frozen trunk. Domain specialists are LoRA branches
trained with GRPO (Group Relative Policy Optimization): for each prompt, a group of
G sampled completions is scored, and each completion's advantage is its reward's
z-score within the group, so no learned critic/value model is needed.

A branch is merged into the serving pool only if:
  * the base weights digest is unchanged after training (trunk stayed frozen),
  * specialist reward improved, and
  * generalist benchmark score retains at least ``retention_floor`` of the base.

Actual gradient steps are delegated to a ``LoRABackend`` (e.g. a PEFT/TRL worker);
this module owns the math and the gates, which is what CI can verify.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, Field


class FrozenTrunkViolation(RuntimeError):
    """Base model weights changed during branch training."""


def grpo_advantages(rewards: Sequence[float], eps: float = 1e-6) -> list[float]:
    """Group-relative advantages: (r_i - mean) / (std + eps). Critic-free."""
    if not rewards:
        return []
    n = len(rewards)
    mean = sum(rewards) / n
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / n)
    return [(r - mean) / (std + eps) for r in rewards]


def grpo_surrogate_loss(
    logp_new: Sequence[float],
    logp_old: Sequence[float],
    advantages: Sequence[float],
    clip_eps: float = 0.2,
    kl_beta: float = 0.0,
    logp_ref: Sequence[float] | None = None,
) -> float:
    """Clipped PPO-style objective with group-relative advantages (to be minimised).

    Optional KL penalty uses the unbiased k3 estimator against the frozen reference.
    """
    if not (len(logp_new) == len(logp_old) == len(advantages)):
        raise ValueError("length mismatch")
    total = 0.0
    for i, (ln, lo, a) in enumerate(zip(logp_new, logp_old, advantages, strict=True)):
        ratio = math.exp(ln - lo)
        clipped = min(max(ratio, 1 - clip_eps), 1 + clip_eps)
        term = -min(ratio * a, clipped * a)
        if kl_beta and logp_ref is not None:
            d = logp_ref[i] - ln
            term += kl_beta * (math.exp(d) - d - 1)
        total += term
    return total / max(1, len(advantages))


class LoRABranchSpec(BaseModel):
    domain: str
    base_model_id: str
    rank: int = Field(default=16, ge=1, le=256)
    alpha: int = Field(default=32, ge=1)
    target_modules: list[str] = Field(default_factory=lambda: ["q_proj", "v_proj"])
    retention_floor: float = Field(default=0.98, gt=0.0, le=1.0)
    group_size: int = Field(default=8, ge=2)


class RolloutGroup(BaseModel):
    prompt: str
    rewards: list[float]
    logp_old: list[float]


class LoRABackend(Protocol):
    def base_weights_digest(self) -> str: ...
    def train_step(self, spec: LoRABranchSpec, prompt: str, advantages: list[float]) -> float: ...
    def eval_generalist(self, adapter: str | None) -> float: ...
    def eval_specialist(self, adapter: str | None) -> float: ...
    def export_adapter(self, spec: LoRABranchSpec) -> str: ...


@dataclass(frozen=True)
class BranchReport:
    domain: str
    adapter_id: str | None
    accepted: bool
    reason: str
    base_generalist: float
    branch_generalist: float
    base_specialist: float
    branch_specialist: float
    retention: float
    mean_loss: float


class BranchTrainer:
    def __init__(self, backend: LoRABackend) -> None:
        self.backend = backend

    def train_branch(self, spec: LoRABranchSpec, groups: Sequence[RolloutGroup]) -> BranchReport:
        for g in groups:
            if len(g.rewards) != spec.group_size or len(g.logp_old) != spec.group_size:
                raise ValueError(f"group for '{g.prompt[:30]}' must have {spec.group_size} samples")
        trunk_before = self.backend.base_weights_digest()
        base_gen = self.backend.eval_generalist(None)
        base_spec = self.backend.eval_specialist(None)

        losses = [
            self.backend.train_step(spec, g.prompt, grpo_advantages(g.rewards)) for g in groups
        ]
        if self.backend.base_weights_digest() != trunk_before:
            raise FrozenTrunkViolation(f"base weights for {spec.base_model_id} were modified")

        adapter = self.backend.export_adapter(spec)
        br_gen = self.backend.eval_generalist(adapter)
        br_spec = self.backend.eval_specialist(adapter)
        retention = br_gen / base_gen if base_gen > 0 else 0.0
        mean_loss = sum(losses) / len(losses) if losses else 0.0

        if retention < spec.retention_floor:
            accepted, reason = (
                False,
                f"Retention {retention:.3f} < floor {spec.retention_floor:.3f}",
            )
        elif br_spec <= base_spec:
            accepted, reason = False, f"No specialist gain ({br_spec:.3f} <= {base_spec:.3f})"
        else:
            accepted, reason = True, "Branch accepted: specialist gain with generalist retention."
        return BranchReport(
            domain=spec.domain,
            adapter_id=adapter if accepted else None,
            accepted=accepted,
            reason=reason,
            base_generalist=base_gen,
            branch_generalist=br_gen,
            base_specialist=base_spec,
            branch_specialist=br_spec,
            retention=retention,
            mean_loss=mean_loss,
        )
