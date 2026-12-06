from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

import pytest

from compiler.skill_compiler import VerifiedTrace
from cortex.map_reduce import TaskSpec, WorkerTrajectory
from cortex.verifier import NeuroSymbolicVerifier, ProposedAction

FEE_SKILL = """
def execute_skill(payload):
    amount = int(payload["amount_cents"])
    fee = max(30, amount * 3 // 100)
    return {"fee_cents": fee, "net_cents": amount - fee}
"""


class FakeModel:
    def __init__(self, name: str, reply: str = "ok") -> None:
        self.name = name
        self.reply = reply
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    async def generate(self, prompt: str, tools: Sequence[str]) -> str:
        self.calls.append((prompt, tuple(tools)))
        return f"{self.name}:{self.reply}"


class FakeSynthesizer:
    def __init__(self, code: str = FEE_SKILL) -> None:
        self.code = code
        self.calls = 0

    async def synthesize_python_skill(
        self, task_signature: str, examples: list[VerifiedTrace]
    ) -> str:
        self.calls += 1
        return self.code


def finance_action(action_id: str, amount: int, balance: int = 100_000) -> ProposedAction:
    return ProposedAction(
        action_id=action_id,
        domain="finance",
        payload={
            "balances": {"ops": balance, "vendor": 0},
            "transfers": [{"from": "ops", "to": "vendor", "amount": amount}],
            "daily_spent_cents": 0,
            "daily_limit_cents": 50_000,
        },
        rationale="pay vendor",
    )


class ScriptedRunner:
    """Worker i returns plan[i]; 'sleep' makes it time out, 'boom' makes it raise."""

    def __init__(self, plan: list[tuple[Any, int, float]]) -> None:
        self.plan = plan

    async def run_branch(self, task: TaskSpec, seed: int) -> WorkerTrajectory:
        action, tokens, conf = self.plan[seed]
        if action == "sleep":
            await asyncio.sleep(10)
        if action == "boom":
            raise RuntimeError("worker crashed")
        return WorkerTrajectory(
            worker_id=seed, proposed_action=action, tokens_used=tokens, confidence=conf
        )


def fee_trace(i: int, amount: int) -> VerifiedTrace:
    fee = max(30, amount * 3 // 100)
    return VerifiedTrace(
        trace_id=f"tr-{i}",
        task_signature="fee_calc",
        input_payload={"amount_cents": amount},
        expected_output={"fee_cents": fee, "net_cents": amount - fee},
        tokens_burned=1_200,
    )


@pytest.fixture
def verifier() -> NeuroSymbolicVerifier:
    return NeuroSymbolicVerifier()


@pytest.fixture
def hmac_secret() -> bytes:
    return b"k" * 32  # test-only key
