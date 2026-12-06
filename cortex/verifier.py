"""Laws 10 & 11 — Neuro-Symbolic Invariant Verification.

High-stakes mutations are gated behind symbolic checks rather than model judgement:

* ``finance``   — Z3 proves money conservation, non-negative balances, daily limits and a
                  per-account blast-radius cap for a batch of transfers.
* ``infra``     — Z3 proves the change touches at most ``max_blast_radius_pct`` of the fleet.
* ``sql``       — a lexical gate admits only a single read-only statement.
* ``code_patch``— an AST sandbox admits only pure, import-free function definitions.

Anything else is denied by default.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import z3
from pydantic import BaseModel, Field

Domain = Literal["finance", "sql", "code_patch", "infra"]


class ProposedAction(BaseModel):
    action_id: str
    domain: Domain
    payload: dict[str, Any]
    rationale: str = Field(default="", max_length=512)


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    verifier_name: str
    proof_or_error: str


class SandboxViolation(Exception):
    """Raised when source code fails the AST sandbox."""


# ---------------------------------------------------------------------------
# AST pure-function sandbox
# ---------------------------------------------------------------------------

FORBIDDEN_AST_NODES: tuple[type[ast.AST], ...] = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.AsyncFunctionDef,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
    ast.ClassDef,
    ast.Delete,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.Raise,
)
FORBIDDEN_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "input",
        "breakpoint",
        "help",
        "memoryview",
        "type",
        "object",
        "super",
        "print",
    }
)
SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


def check_pure_source(source: str) -> str | None:
    """Returns ``None`` if ``source`` passes the sandbox, else a human-readable reason."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"
    for stmt in tree.body:
        if not isinstance(stmt, ast.FunctionDef):
            return f"Top-level statement '{type(stmt).__name__}' not allowed; only def"
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN_AST_NODES):
            return f"Forbidden AST construct '{type(node).__name__}'"
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return f"Dunder name '{node.id}' not allowed"
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return f"Private/dunder attribute '.{node.attr}' not allowed"
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in FORBIDDEN_CALLS
        ):
            return f"Forbidden call '{node.func.id}()'"
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            return "Decorators not allowed"
    return None


def load_pure_function(source: str, entrypoint: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """AST-checks ``source`` then executes it with a minimal builtin set.

    This is defence in depth for code that already passed verification, not a
    substitute for process isolation (see ``kernel/src/microvm.rs``).
    """
    reason = check_pure_source(source)
    if reason is not None:
        raise SandboxViolation(reason)
    namespace: dict[str, Any] = {"__builtins__": dict(SAFE_BUILTINS)}
    exec(compile(source, f"<skill:{entrypoint}>", "exec"), namespace)
    fn = namespace.get(entrypoint)
    if not callable(fn):
        raise SandboxViolation(f"Missing '{entrypoint}' entrypoint")
    typed: Callable[[dict[str, Any]], dict[str, Any]] = fn
    return typed


# ---------------------------------------------------------------------------
# SQL read-only gate
# ---------------------------------------------------------------------------

_SQL_WRITE_KEYWORDS = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "MERGE",
        "UPSERT",
        "REPLACE",
        "DROP",
        "ALTER",
        "CREATE",
        "TRUNCATE",
        "RENAME",
        "GRANT",
        "REVOKE",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "VACUUM",
        "COPY",
        "CALL",
        "EXEC",
        "EXECUTE",
        "LOAD",
        "INTO",
        "LOCK",
        "SET",
        "COMMIT",
        "ROLLBACK",
        "BEGIN",
    }
)
_SQL_READ_STARTS = frozenset({"SELECT", "WITH", "EXPLAIN", "VALUES"})


def _strip_sql_literals(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    sql = re.sub(r"'(?:[^']|'')*'", "''", sql)
    sql = re.sub(r'"(?:[^"]|"")*"', '""', sql)
    return sql


def check_read_only_sql(sql: str) -> str | None:
    """Returns ``None`` if ``sql`` is a single read-only statement, else a reason."""
    if "/*" in sql and "*/" not in sql:
        return "Unterminated block comment"
    body = _strip_sql_literals(sql).strip().rstrip(";").strip()
    if not body:
        return "Empty statement"
    if ";" in body:
        return "Multiple statements not allowed"
    words = [w.upper() for w in re.findall(r"[A-Za-z_]+", body)]
    if not words or words[0] not in _SQL_READ_STARTS:
        return f"Statement must start with one of {sorted(_SQL_READ_STARTS)}"
    bad = sorted(set(words) & _SQL_WRITE_KEYWORDS)
    if bad:
        return f"Write/DDL keyword(s) {bad} not allowed"
    return None


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------


class NeuroSymbolicVerifier:
    """Default-deny symbolic gate for proposed mutations."""

    def __init__(self, max_blast_radius_pct: int = 20, solver_timeout_ms: int = 5_000) -> None:
        self.max_blast_radius_pct = max_blast_radius_pct
        self.solver_timeout_ms = solver_timeout_ms

    async def verify(self, action: ProposedAction) -> VerificationResult:
        return self.verify_sync(action)

    def verify_sync(self, action: ProposedAction) -> VerificationResult:
        if action.domain == "finance":
            return self.verify_financial_invariants(action.payload)
        if action.domain == "code_patch":
            return self.verify_python_ast_sandbox(str(action.payload.get("code", "")))
        if action.domain == "sql":
            return self.verify_sql_read_only(str(action.payload.get("query", "")))
        if action.domain == "infra":
            return self.verify_infra_blast_radius(action.payload)
        return VerificationResult(False, "DefaultDenyGate", f"No verifier for '{action.domain}'.")

    # -- finance ------------------------------------------------------------
    @staticmethod
    def _normalise_finance(payload: dict[str, Any]) -> dict[str, Any]:
        """Accepts either the multi-leg ledger form or the single-transfer shorthand."""
        if "balances" in payload:
            return payload
        return {
            "balances": {
                "src": int(payload["current_balance_cents"]),
                "dst": int(payload.get("destination_balance_cents", 0)),
            },
            "transfers": [
                {"from": "src", "to": "dst", "amount": int(payload["transfer_amount_cents"])}
            ],
            "daily_spent_cents": payload.get("daily_spent_cents", 0),
            "daily_limit_cents": payload.get("daily_limit_cents", 0),
        }

    def verify_financial_invariants(self, payload: dict[str, Any]) -> VerificationResult:
        name = "Z3FinanceVerifier"
        try:
            p = self._normalise_finance(payload)
            balances = {str(k): int(v) for k, v in dict(p["balances"]).items()}
            legs = [(str(t["from"]), str(t["to"]), int(t["amount"])) for t in p["transfers"]]
            spent_v = int(p.get("daily_spent_cents", 0))
            limit_v = int(p.get("daily_limit_cents", 0))
            radius = int(p.get("max_blast_radius_pct", self.max_blast_radius_pct))
        except (KeyError, ValueError, TypeError) as exc:
            return VerificationResult(False, name, f"Malformed input: {exc!r}")
        if not legs:
            return VerificationResult(False, name, "No transfers.")
        unknown = {a for f, t, _ in legs for a in (f, t)} - balances.keys()
        if unknown:
            return VerificationResult(False, name, f"Unknown accounts: {sorted(unknown)}")

        pre = {a: z3.Int(f"pre_{a}") for a in balances}
        amt = [z3.Int(f"amt_{i}") for i in range(len(legs))]
        post: dict[str, Any] = {a: pre[a] for a in balances}
        outflow: dict[str, Any] = {a: z3.IntVal(0) for a in balances}
        for i, (src, dst, _) in enumerate(legs):
            post[src] = post[src] - amt[i]
            post[dst] = post[dst] + amt[i]
            outflow[src] = outflow[src] + amt[i]
        spent, limit = z3.Ints("spent limit")
        total_out = z3.Sum(amt) if len(amt) > 1 else amt[0]

        facts = [pre[a] == v for a, v in balances.items()]
        facts += [amt[i] == leg[2] for i, leg in enumerate(legs)]
        facts += [spent == spent_v, limit == limit_v]
        invariants = {
            "positive_amounts": z3.And([a > 0 for a in amt]),
            "conservation": z3.Sum(list(post.values())) == z3.Sum(list(pre.values())),
            "no_overdraft": z3.And([post[a] >= 0 for a in balances]),
            "daily_limit": spent + total_out <= limit,
            "blast_radius": z3.And(
                [outflow[a] * 100 <= pre[a] * radius for a in balances if a in outflow]
            ),
        }
        # Prove each invariant valid under the facts: (facts AND NOT inv) must be UNSAT.
        for inv_name, inv in invariants.items():
            s = z3.Solver()
            s.set("timeout", self.solver_timeout_ms)
            s.add(*facts)
            s.add(z3.Not(inv))
            res = s.check()
            if res == z3.sat:
                return VerificationResult(
                    False, name, f"UNSAT invariant '{inv_name}' (counterexample found)"
                )
            if res != z3.unsat:
                return VerificationResult(False, name, f"Solver returned {res} for '{inv_name}'")
        post_vals = dict(balances)
        for src, dst, a in legs:
            post_vals[src] -= a
            post_vals[dst] += a
        return VerificationResult(
            True, name, f"PROVED {sorted(invariants)}; post_balances={post_vals}"
        )

    # -- infra --------------------------------------------------------------
    def verify_infra_blast_radius(self, payload: dict[str, Any]) -> VerificationResult:
        name = "Z3BlastRadiusVerifier"
        try:
            affected_v = int(payload["affected_hosts"])
            total_v = int(payload["total_hosts"])
            radius_v = int(payload.get("max_blast_radius_pct", self.max_blast_radius_pct))
        except (KeyError, ValueError, TypeError) as exc:
            return VerificationResult(False, name, f"Malformed input: {exc!r}")
        affected, total, radius = z3.Ints("affected total radius")
        s = z3.Solver()
        s.add(affected == affected_v, total == total_v, radius == radius_v)
        s.add(z3.Not(z3.And(total > 0, affected >= 0, affected * 100 <= total * radius)))
        if s.check() == z3.unsat:
            return VerificationResult(True, name, f"PROVED {affected_v}/{total_v} <= {radius_v}%")
        return VerificationResult(False, name, f"Blast radius {affected_v}/{total_v} > {radius_v}%")

    # -- sql / code ---------------------------------------------------------
    @staticmethod
    def verify_sql_read_only(sql: str) -> VerificationResult:
        reason = check_read_only_sql(sql)
        if reason is None:
            return VerificationResult(True, "SQLReadOnlyGate", "Single read-only statement.")
        return VerificationResult(False, "SQLReadOnlyGate", reason)

    @staticmethod
    def verify_python_ast_sandbox(source_code: str) -> VerificationResult:
        reason = check_pure_source(source_code)
        if reason is None:
            return VerificationResult(
                True, "ASTSkillVerifier", "AST verified: pure function defs only."
            )
        return VerificationResult(False, "ASTSkillVerifier", reason)
