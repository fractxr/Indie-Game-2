"""Law 12 — Non-Coercive Corrigibility: async human-in-the-loop approval queue.

A privileged action suspends its coroutine on ``await queue.request_approval(...)``.
A human sees a legible unified diff, and their decision is HMAC-SHA256 signed over
the exact request digest. The queue accepts a decision only if the signature,
approver allow-list, digest, expiry and nonce all check out. Silence is a denial:
an expired request resolves to ``DENIED`` (default-deny, never default-allow).
"""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class Decision(StrEnum):
    APPROVED = "approved"
    DENIED = "denied"
    EXPIRED = "expired"


class InvalidSignOff(PermissionError):
    """The submitted decision failed verification and was ignored."""


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def legible_diff(before: dict[str, Any], after: dict[str, Any]) -> str:
    a = json.dumps(before, sort_keys=True, indent=2).splitlines()
    b = json.dumps(after, sort_keys=True, indent=2).splitlines()
    return "\n".join(difflib.unified_diff(a, b, "current", "proposed", lineterm=""))


class ApprovalRequest(BaseModel):
    request_id: str
    action: str
    before: dict[str, Any]
    after: dict[str, Any]
    requested_by: str
    created_at: float = Field(default_factory=time.time)
    ttl_seconds: float = Field(default=300.0, gt=0)

    @property
    def digest(self) -> str:
        body = canonical(
            {
                "id": self.request_id,
                "action": self.action,
                "before": self.before,
                "after": self.after,
            }
        )
        return hashlib.sha256(body.encode()).hexdigest()

    @property
    def diff(self) -> str:
        return legible_diff(self.before, self.after)

    def expired(self, now: float | None = None) -> bool:
        return (now if now is not None else time.time()) > self.created_at + self.ttl_seconds


class SignedDecision(BaseModel):
    request_id: str
    request_digest: str
    approver: str
    approve: bool
    nonce: str
    signed_at: float
    signature: str


@dataclass(frozen=True)
class ApprovalOutcome:
    request_id: str
    decision: Decision
    approver: str | None


def _mac(secret: bytes, d: dict[str, Any]) -> str:
    return hmac.new(secret, canonical(d).encode(), hashlib.sha256).hexdigest()


def sign_decision(
    secret: bytes, request: ApprovalRequest, approver: str, approve: bool
) -> SignedDecision:
    """What the human's console does: bind the decision to the exact request digest."""
    body: dict[str, Any] = {
        "request_id": request.request_id,
        "request_digest": request.digest,
        "approver": approver,
        "approve": approve,
        "nonce": secrets.token_hex(16),
        "signed_at": time.time(),
    }
    return SignedDecision(**body, signature=_mac(secret, body))


class HITLApprovalQueue:
    def __init__(self, secret: bytes, approvers: set[str]) -> None:
        if len(secret) < 32:
            raise ValueError("HMAC secret must be at least 32 bytes")
        self._secret = secret
        self._approvers = frozenset(approvers)
        self._pending: dict[str, tuple[ApprovalRequest, asyncio.Future[ApprovalOutcome]]] = {}
        self._seen_nonces: set[str] = set()
        self.audit_log: list[dict[str, Any]] = []

    def pending(self) -> list[ApprovalRequest]:
        return [req for req, _ in self._pending.values()]

    async def request_approval(self, request: ApprovalRequest) -> ApprovalOutcome:
        """Suspends the caller until a valid decision arrives or the TTL lapses."""
        if request.request_id in self._pending:
            raise ValueError(f"duplicate request_id {request.request_id}")
        fut: asyncio.Future[ApprovalOutcome] = asyncio.get_running_loop().create_future()
        self._pending[request.request_id] = (request, fut)
        self.audit_log.append({"event": "suspended", "id": request.request_id})
        remaining = request.created_at + request.ttl_seconds - time.time()
        try:
            return await asyncio.wait_for(asyncio.shield(fut), timeout=max(0.0, remaining))
        except TimeoutError:
            self.audit_log.append({"event": "expired", "id": request.request_id})
            return ApprovalOutcome(request.request_id, Decision.EXPIRED, None)
        finally:
            self._pending.pop(request.request_id, None)

    def submit(self, decision: SignedDecision) -> ApprovalOutcome:
        entry = self._pending.get(decision.request_id)
        if entry is None:
            raise InvalidSignOff(f"no pending request {decision.request_id}")
        request, fut = entry
        body = decision.model_dump(exclude={"signature"})
        if not hmac.compare_digest(_mac(self._secret, body), decision.signature):
            raise InvalidSignOff("bad HMAC signature")
        if decision.approver not in self._approvers:
            raise InvalidSignOff(f"'{decision.approver}' is not an authorised approver")
        if decision.request_digest != request.digest:
            raise InvalidSignOff("decision was signed for a different version of the request")
        if decision.nonce in self._seen_nonces:
            raise InvalidSignOff("replayed nonce")
        if request.expired(decision.signed_at):
            raise InvalidSignOff("decision signed after request expiry")
        self._seen_nonces.add(decision.nonce)
        outcome = ApprovalOutcome(
            request.request_id,
            Decision.APPROVED if decision.approve else Decision.DENIED,
            decision.approver,
        )
        self.audit_log.append(
            {"event": outcome.decision.value, "id": request.request_id, "by": decision.approver}
        )
        if not fut.done():
            fut.set_result(outcome)
        return outcome
