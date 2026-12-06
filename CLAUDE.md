# AEGIS-16 Core — Repository Constitution

## Mission
Engineer the production-grade hybrid Rust + Python `AEGIS-16` autonomous agent runtime,
governed by the 16 Time-Invariant Systems Laws in `docs/UNIVERSAL_CANON.md`, alongside the
5-Volume Systems Manual. Read the canon before designing a module or changing an invariant.

## Ownership (non-negotiable)
1. **Rust kernel (`kernel/src/`)** owns every deterministic control-plane invariant:
   token-bucket cost governor (L1), event-sourced WAL + idempotency + saga undo (L5, L13),
   Blake3 cycle breaker (L8), taint lattice (L15), out-of-band watchdog + kill switch
   (L7, L12), Firecracker/vsock isolation (L8, L10), and the < 1 ms reflex envelope (L16).
2. **Python cortex & compiler (`cortex/`, `compiler/`)** own cascade routing + stigmergic
   blackboard (L2, L7, L14), 3-phase memory (L3), verifier-gated map-reduce (L6), Z3/AST/SQL
   verification (L10, L11), the async HITL queue (L12), skill compilation (L4) and GRPO LoRA
   branch forking (L9).
3. **Verification gate:** run `./scripts/verify_aegis.sh` and get exit code 0 before
   finishing any task or opening a PR.

## The 16 Laws (one line each)
1. Conservation of Intelligence: no big unverified generations; dollar ceiling per task tree.
2. Structural Leverage: ≤ 8 tools/turn; compiled → cache → System-1 → System-2.
3. State Compression: raw turns → typed episode diffs → BM25+vector; retrieval ≤ reasoning budget.
4. Self-Deleting Scaffolding: ≥ 3 verified traces → AST + 100% replay → O(1) skill.
5. Decoupled Control-Plane: append-only, hash-chained WAL; workers are disposable.
6. Bounded Map-Reduce: K ≤ 16 timed workers, verifier filter, hash dedupe, one diff.
7. Out-of-Band Telemetry: an independent watchdog sees raw tool streams.
8. Cycle Detection & Containment: Blake3 frame hashing; untrusted code in air-gapped microVMs.
9. Architectural Forking: frozen trunk; GRPO LoRA branches with a retention floor.
10. Sub-Agent Containment: synthesized code is pure-def only, sandboxed.
11. Neuro-Symbolic Verification: Z3 proofs for finance/infra; read-only SQL; default deny.
12. Non-Coercive Corrigibility: latched kill switch with SIGKILL; HMAC-signed HITL; silence = deny.
13. Idempotency & Rollback: Blake3 idempotency keys; LIFO compensations.
14. Stigmergic Coordination: typed blackboard with ETag compare-and-swap.
15. Taint Tracking: 4-level provenance; untrusted data never reaches privileged sinks.
16. Reflex Envelope: zero-allocation clamp, < 1 ms, brakes on E-stop/stale/collision.

## Directory topology
- `kernel/` — Rust crate `aegis-kernel`, PyO3 module `aegis_kernel`
  - `governor.rs` (L1) · `control_plane.rs` (L5, L13) · `watchdog.rs` (L7, L12)
  - `cycle_breaker.rs` (L8) · `microvm.rs` (L8, L10, L12) · `vsock_bridge.rs` (L8, L10)
  - `taint.rs` (L15) · `reflex_envelope.rs` (L16) · `lib.rs` (`PyAegisKernel` facade)
- `cortex/` — `router.py` (L2, L7, L14) · `memory.py` (L3) · `map_reduce.py` (L6, L11)
  · `verifier.py` (L10, L11) · `hitl_queue.py` (L12)
- `compiler/` — `skill_compiler.py` (L2, L4, L10) · `branch_trainer.py` (L9)
- `tests/` — `test_aegis_e2e.py` (Rust + Python lifecycle), `test_cortex.py`, `test_compiler.py`
- `scripts/verify_aegis.sh` — the single CI gate

## Commands
```bash
./scripts/verify_aegis.sh                     # full gate (creates .venv if needed)
cargo test --manifest-path kernel/Cargo.toml  # Rust unit tests only
maturin develop --release                     # rebuild aegis_kernel into the active venv
pytest -v tests/                              # Python + integration tests
ruff check . && ruff format --check . && mypy # lint + strict types
```

## Hard invariants for contributors
1. Never bypass `OutOfBandWatchdog` kill switches, `InformationFlowGate` taint checks, or
   `NeuroSymbolicVerifier` proofs. Policy rejections raise; never catch-and-continue.
2. Every external side effect needs a deterministic `idempotency_key` and, where reversible,
   a compensation spec for LIFO undo.
3. New verifier domains are default-deny until a symbolic check exists.
4. Keep the kernel's pure modules free of PyO3; only `lib.rs` touches Python.
5. Python stays `mypy --strict` clean with no circular imports (`router` ← `memory` only).
6. Never weaken a test to get green. Fix the code or change the law in the canon first.
7. No secrets in the tree; the verify script scans for keys.

## Parallel work
Split work by non-overlapping scopes (`kernel/`, `cortex/`, `compiler/`, `tests/`, `docs/`)
and state target files, acceptance criteria and forbidden paths in each work order.
Record build quirks and corrections in `PROJECT_INSTRUCTIONS.md` under "Lessons".
