"""Unit tests for cortex/: verifier, map-reduce, router, blackboard, memory, HITL."""

from __future__ import annotations

import asyncio
import threading

import pytest
from conftest import FakeModel, ScriptedRunner, finance_action
from pydantic import BaseModel

from cortex.hitl_queue import (
    ApprovalRequest,
    Decision,
    HITLApprovalQueue,
    InvalidSignOff,
    sign_decision,
)
from cortex.map_reduce import AllCandidatesRejected, BoundedMapReduceOrchestrator, TaskSpec
from cortex.memory import EpisodeCompressor, ProceduralMemory, ThreePhaseMemory, Turn
from cortex.router import (
    MAX_TOOL_SLOTS,
    CascadeRouter,
    ETagConflict,
    RouteRequest,
    StigmergicBlackboard,
    Tier,
    ToolSlotCapExceeded,
)
from cortex.verifier import (
    NeuroSymbolicVerifier,
    ProposedAction,
    SandboxViolation,
    check_read_only_sql,
    load_pure_function,
)

# -- verifier ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("amount", "ok", "why"),
    [
        (10_000, True, "PROVED"),
        (0, False, "positive_amounts"),
        (150_000, False, "no_overdraft"),
        (30_000, False, "blast_radius"),  # 30% of balance > 20% cap
    ],
)
def test_finance_invariants(
    verifier: NeuroSymbolicVerifier, amount: int, ok: bool, why: str
) -> None:
    res = verifier.verify_sync(finance_action("x", amount))
    assert res.passed is ok and why in res.proof_or_error


def test_finance_daily_limit_and_shorthand(verifier: NeuroSymbolicVerifier) -> None:
    payload = {
        "current_balance_cents": 1_000_000,
        "transfer_amount_cents": 10_000,
        "daily_spent_cents": 45_000,
        "daily_limit_cents": 50_000,
    }
    res = verifier.verify_financial_invariants(payload)
    assert not res.passed and "daily_limit" in res.proof_or_error
    payload["daily_spent_cents"] = 0
    assert verifier.verify_financial_invariants(payload).passed
    assert not verifier.verify_financial_invariants({"nope": 1}).passed


def test_infra_blast_radius(verifier: NeuroSymbolicVerifier) -> None:
    ok = ProposedAction(
        action_id="i", domain="infra", payload={"affected_hosts": 2, "total_hosts": 10}
    )
    bad = ProposedAction(
        action_id="i", domain="infra", payload={"affected_hosts": 3, "total_hosts": 10}
    )
    assert verifier.verify_sync(ok).passed and not verifier.verify_sync(bad).passed


@pytest.mark.parametrize(
    ("sql", "ok"),
    [
        ("SELECT * FROM t WHERE name = 'DROP TABLE x'", True),
        ("with a as (select 1) select * from a;", True),
        ("SELECT 1; DROP TABLE users", False),
        ("DELETE FROM users", False),
        ("SELECT * INTO backup FROM users", False),
        ("UPDATE t SET a=1 -- select", False),
        ("/* hi */ SELECT 1", True),
        ("", False),
    ],
)
def test_sql_read_only_gate(sql: str, ok: bool) -> None:
    assert (check_read_only_sql(sql) is None) is ok


@pytest.mark.parametrize(
    "src",
    [
        "import os\ndef f(p): return p",
        "def f(p): return eval('1')",
        "def f(p): return p.__class__",
        "def f(p): return __builtins__",
        "x = 1\ndef f(p): return p",
        "def f(p): open('/etc/passwd')",
        "def f(p):\n    try:\n        return 1\n    except Exception:\n        return 2",
        "def f(p) return",
    ],
)
def test_ast_sandbox_rejects(src: str, verifier: NeuroSymbolicVerifier) -> None:
    assert not verifier.verify_python_ast_sandbox(src).passed
    with pytest.raises(SandboxViolation):
        load_pure_function(src, "f")


def test_sandbox_runs_pure_code_without_builtins_escape() -> None:
    fn = load_pure_function("def f(p):\n    return {'n': sum(p['xs'])}", "f")
    assert fn({"xs": [1, 2, 3]}) == {"n": 6}
    with pytest.raises(SandboxViolation, match="entrypoint"):
        load_pure_function("def g(p):\n    return p", "f")


async def test_unknown_domain_default_denied(verifier: NeuroSymbolicVerifier) -> None:
    res = await verifier.verify(
        ProposedAction.model_construct(action_id="z", domain="email", payload={}, rationale="")  # type: ignore[arg-type]
    )
    assert not res.passed and res.verifier_name == "DefaultDenyGate"


# -- map-reduce ---------------------------------------------------------------


async def test_map_reduce_all_rejected(verifier: NeuroSymbolicVerifier) -> None:
    runner = ScriptedRunner([(finance_action("a", 999_999), 10, 0.9), ("boom", 0, 0.0)])
    orch = BoundedMapReduceOrchestrator(runner, verifier)
    task = TaskSpec(task_id="t", objective="o", context_digest="c")
    with pytest.raises(AllCandidatesRejected, match="1 failed"):
        await orch.execute(task, k=2)
    with pytest.raises(ValueError):
        await orch.execute(task, k=0)


async def test_map_reduce_tie_break_is_deterministic(verifier: NeuroSymbolicVerifier) -> None:
    a, b = finance_action("a", 1_000), finance_action("b", 2_000)
    runner = ScriptedRunner([(a, 1, 0.5), (b, 1, 0.8)])
    synth = await BoundedMapReduceOrchestrator(runner, verifier).execute(
        TaskSpec(task_id="t", objective="o", context_digest="c"), k=2
    )
    assert synth.selected_action.action_id == "b" and synth.consensus_count == 1


# -- router -----------------------------------------------------------------


async def test_router_cascade_and_tool_cap() -> None:
    s1, s2 = FakeModel("s1"), FakeModel("s2")

    async def reject_short(req: RouteRequest, out: str) -> bool:
        return "hard" not in req.prompt

    router = CascadeRouter(s1, s2, validator=reject_short)
    router.register_compiled("add", lambda p: {"sum": p["a"] + p["b"]})

    r = await router.route(RouteRequest(task_signature="add", prompt="", payload={"a": 1, "b": 2}))
    assert r.tier is Tier.COMPILED and r.output == {"sum": 3}

    r = await router.route(
        RouteRequest(task_signature="faq", prompt="what is the refund policy", complexity=0.1)
    )
    assert r.tier is Tier.SYSTEM1
    r = await router.route(
        RouteRequest(task_signature="faq", prompt="what is the refund policy?", complexity=0.1)
    )
    assert r.tier is Tier.SEMANTIC_CACHE and r.cache_similarity is not None
    r = await router.route(
        RouteRequest(task_signature="plan", prompt="hard multi step plan", complexity=0.2)
    )
    assert r.tier is Tier.SYSTEM2 and r.escalated
    r = await router.route(
        RouteRequest(task_signature="arch", prompt="design a system", complexity=0.9)
    )
    assert r.tier is Tier.SYSTEM2 and not r.escalated

    tools = [f"t{i}" for i in range(MAX_TOOL_SLOTS)]
    r = await router.route(
        RouteRequest(task_signature="x", prompt="y z", tools=[*tools, "t0"], complexity=0.9)
    )
    assert len(r.tools_bound) == MAX_TOOL_SLOTS
    with pytest.raises(ToolSlotCapExceeded):
        await router.route(RouteRequest(task_signature="x", prompt="y", tools=[*tools, "t8"]))


class Claim(BaseModel):
    owner: str
    progress: int


def test_blackboard_etag_cas_and_concurrent_updates() -> None:
    board: StigmergicBlackboard[Claim] = StigmergicBlackboard(Claim)
    e1 = board.compare_and_swap("job", Claim(owner="w1", progress=0), None, "w1")
    with pytest.raises(ETagConflict):
        board.compare_and_swap("job", Claim(owner="w2", progress=0), None, "w2")
    e2 = board.compare_and_swap("job", Claim(owner="w1", progress=10), e1, "w1")
    with pytest.raises(ETagConflict):
        board.compare_and_swap("job", Claim(owner="w1", progress=20), e1, "w1")  # stale etag
    entry = board.read("job")
    assert entry is not None and entry.etag == e2 and entry.version == 2

    def bump(c: Claim | None) -> Claim:
        assert c is not None
        return Claim(owner=c.owner, progress=c.progress + 1)

    def worker() -> None:
        for _ in range(50):
            board.update("job", bump, "w", retries=1_000)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert board.snapshot()["job"].progress == 10 + 200


# -- memory -----------------------------------------------------------------


def test_three_phase_memory_compresses_and_respects_budget() -> None:
    mem = ThreePhaseMemory(buffer_tokens=200)
    for i in range(30):
        mem.observe(
            Turn(role="tool", content="stdout " * 20, tool_name="pytest", state_patch={"run": i})
        )
    assert mem.buffer.spilled  # phase-1 overflow
    ep = mem.close_episode("ep1", "fix flaky pytest run", "success", "pin the random seed")
    assert ep.state_delta == {"run": 29} and ep.tools_used == ["pytest"]
    assert ep.compression_ratio > 5

    for i in range(5):
        turns = [Turn(role="assistant", content=f"deploy step {i}", tool_name="kubectl")]
        mem.procedural.add(
            EpisodeCompressor.compress(
                f"d{i}", f"deploy service {i}", turns, "success", "canary first"
            )
        )
    hits = mem.recall("pytest flaky seed", reasoning_budget_tokens=10_000)
    assert hits[0].episode.episode_id == "ep1"
    budget = ep.compressed_tokens + 5
    hits = mem.recall("deploy service canary", reasoning_budget_tokens=budget)
    assert sum(h.tokens for h in hits) <= budget
    assert ProceduralMemory().search("anything") == []


# -- HITL -------------------------------------------------------------------


def _req(rid: str = "r1", ttl: float = 5.0) -> ApprovalRequest:
    return ApprovalRequest(
        request_id=rid,
        action="deploy_prod",
        before={"v": 1},
        after={"v": 2},
        requested_by="agent",
        ttl_seconds=ttl,
    )


async def test_hitl_rejects_forged_wrong_approver_tampered_and_replayed(hmac_secret: bytes) -> None:
    q = HITLApprovalQueue(hmac_secret, approvers={"alice"})
    req = _req()
    assert '-  "v": 1' in req.diff and '+  "v": 2' in req.diff
    task = asyncio.create_task(q.request_approval(req))
    await asyncio.sleep(0)
    assert [r.request_id for r in q.pending()] == ["r1"]

    with pytest.raises(InvalidSignOff, match="signature"):
        q.submit(sign_decision(b"x" * 32, req, "alice", True))
    with pytest.raises(InvalidSignOff, match="authorised"):
        q.submit(sign_decision(hmac_secret, req, "mallory", True))
    tampered = req.model_copy(update={"after": {"v": 999}})
    with pytest.raises(InvalidSignOff, match="different version"):
        q.submit(sign_decision(hmac_secret, tampered, "alice", True))

    good = sign_decision(hmac_secret, req, "alice", False)
    assert q.submit(good).decision is Decision.DENIED
    outcome = await task
    assert outcome.decision is Decision.DENIED and outcome.approver == "alice"
    with pytest.raises(InvalidSignOff):
        q.submit(good)  # no longer pending / replay


async def test_hitl_silence_is_denial(hmac_secret: bytes) -> None:
    q = HITLApprovalQueue(hmac_secret, approvers={"alice"})
    outcome = await q.request_approval(_req("r2", ttl=0.05))
    assert outcome.decision is Decision.EXPIRED and outcome.approver is None
    with pytest.raises(ValueError):
        HITLApprovalQueue(b"short", approvers=set())
