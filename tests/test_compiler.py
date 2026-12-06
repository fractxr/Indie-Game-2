"""Unit tests for compiler/: skill quarantine and GRPO branch gating."""

from __future__ import annotations

import math

import pytest
from conftest import FakeSynthesizer, fee_trace

from compiler.branch_trainer import (
    BranchTrainer,
    FrozenTrunkViolation,
    LoRABranchSpec,
    RolloutGroup,
    grpo_advantages,
    grpo_surrogate_loss,
)
from compiler.skill_compiler import SkillCompiler
from cortex.verifier import NeuroSymbolicVerifier


async def _compiler_with(code: str, verifier: NeuroSymbolicVerifier) -> SkillCompiler:
    c = SkillCompiler(FakeSynthesizer(code), verifier, min_occurrences=3)
    for i, amt in enumerate((500, 12_000, 99_000)):
        c.record_verified_trace(fee_trace(i, amt))
    return c


async def test_insufficient_traces(verifier: NeuroSymbolicVerifier) -> None:
    c = SkillCompiler(FakeSynthesizer(), verifier)
    c.record_verified_trace(fee_trace(0, 100))
    c.record_verified_trace(fee_trace(0, 100))  # duplicate id ignored
    assert c.trace_count("fee_calc") == 1
    r = await c.compile_and_promote("fee_calc")
    assert not r.promoted and "1/3" in r.reason


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        ("import os\ndef execute_skill(p):\n    return {}", "AST gate"),
        ("def execute_skill(p):\n    return {'fee_cents': 0, 'net_cents': 0}", "mismatch"),
        ("def execute_skill(p):\n    return p['missing']", "crash"),
        ("def other(p):\n    return p", "entrypoint"),
        (
            "def execute_skill(p):\n"
            "    a = int(p['amount_cents'])\n"
            "    f = max(30, a * 3 // 100)\n"
            "    p['seen'] = True\n"
            "    return {'fee_cents': f, 'net_cents': a - f}",
            "impure",
        ),
    ],
)
async def test_quarantine_rejections(
    code: str, reason: str, verifier: NeuroSymbolicVerifier
) -> None:
    c = await _compiler_with(code, verifier)
    r = await c.compile_and_promote("fee_calc")
    assert not r.promoted and reason in r.reason
    assert c.lookup_compiled_skill("fee_calc") is None
    assert len(c.quarantine_attempts("fee_calc")) == 1
    assert c.trace_count("fee_calc") == 3  # traces kept for the next attempt


async def test_promotion_then_no_more_traces(verifier: NeuroSymbolicVerifier) -> None:
    c = await _compiler_with(FakeSynthesizer().code, verifier)
    r = await c.compile_and_promote("fee_calc")
    assert r.promoted and r.compiled_skill is not None
    assert r.compiled_skill({"amount_cents": 1_000}) == {"fee_cents": 30, "net_cents": 970}
    assert c.record_verified_trace(fee_trace(9, 1)) is False
    again = await c.compile_and_promote("fee_calc")
    assert not again.promoted and "Already" in again.reason


# -- GRPO ---------------------------------------------------------------------


def test_grpo_advantages_are_zero_mean_unit_std() -> None:
    adv = grpo_advantages([1.0, 0.0, 0.5, 0.5])
    assert math.isclose(sum(adv), 0.0, abs_tol=1e-9)
    assert math.isclose(math.sqrt(sum(a * a for a in adv) / len(adv)), 1.0, rel_tol=1e-4)
    assert grpo_advantages([0.3, 0.3]) == [0.0, 0.0]
    assert grpo_advantages([]) == []


def test_grpo_surrogate_clips() -> None:
    # ratio = e^1 ≈ 2.72 is clipped to 1.2 for positive advantage.
    assert math.isclose(grpo_surrogate_loss([1.0], [0.0], [1.0]), -1.2)
    assert math.isclose(grpo_surrogate_loss([0.0], [0.0], [-2.0]), 2.0)
    kl = grpo_surrogate_loss([0.0], [0.0], [0.0], kl_beta=0.1, logp_ref=[-0.5])
    assert kl > 0
    with pytest.raises(ValueError):
        grpo_surrogate_loss([0.0], [0.0, 1.0], [1.0])


class FakeLoRA:
    def __init__(self, gen: float, spec: float, mutate_trunk: bool = False) -> None:
        self.gen, self.spec, self.mutate = gen, spec, mutate_trunk
        self.digest = "sha256:base"
        self.steps = 0

    def base_weights_digest(self) -> str:
        return self.digest

    def train_step(self, spec: LoRABranchSpec, prompt: str, advantages: list[float]) -> float:
        self.steps += 1
        if self.mutate:
            self.digest = "sha256:changed"
        return 0.5 / self.steps

    def eval_generalist(self, adapter: str | None) -> float:
        return 0.80 if adapter is None else self.gen

    def eval_specialist(self, adapter: str | None) -> float:
        return 0.40 if adapter is None else self.spec

    def export_adapter(self, spec: LoRABranchSpec) -> str:
        return f"lora-{spec.domain}-r{spec.rank}"


def _groups(n: int = 3) -> list[RolloutGroup]:
    return [
        RolloutGroup(prompt=f"p{i}", rewards=[1, 0, 0.5, 0.2], logp_old=[-1.0] * 4)
        for i in range(n)
    ]


@pytest.mark.parametrize(
    ("gen", "spec", "accepted", "reason"),
    [
        (0.79, 0.70, True, "accepted"),
        (0.70, 0.90, False, "Retention"),
        (0.80, 0.40, False, "No specialist gain"),
    ],
)
def test_branch_retention_gate(gen: float, spec: float, accepted: bool, reason: str) -> None:
    s = LoRABranchSpec(domain="sql", base_model_id="base-8b", group_size=4)
    rep = BranchTrainer(FakeLoRA(gen, spec)).train_branch(s, _groups())
    assert rep.accepted is accepted and reason in rep.reason
    assert (rep.adapter_id is not None) is accepted


def test_frozen_trunk_and_group_size_enforced() -> None:
    s = LoRABranchSpec(domain="sql", base_model_id="base-8b", group_size=4)
    with pytest.raises(FrozenTrunkViolation):
        BranchTrainer(FakeLoRA(0.8, 0.9, mutate_trunk=True)).train_branch(s, _groups())
    with pytest.raises(ValueError, match="4 samples"):
        BranchTrainer(FakeLoRA(0.8, 0.9)).train_branch(
            s, [RolloutGroup(prompt="p", rewards=[1], logp_old=[0])]
        )
