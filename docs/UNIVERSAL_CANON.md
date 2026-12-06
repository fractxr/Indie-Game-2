# The Universal Systems Canon: 16 Time-Invariant Laws

These laws govern every module in `aegis-16-core`. Each entry gives the law, the
invariant the code must hold, and where it is enforced. When a design choice
conflicts with a law, the law wins; change the law here first, in a reviewed PR.

| # | Law | Enforced in |
|---|-----|-------------|
| 1 | Conservation of Intelligence | `kernel/src/governor.rs` |
| 2 | Structural Leverage Over Raw Scale | `cortex/router.py`, `compiler/skill_compiler.py` |
| 3 | Multi-Stage State Compression | `cortex/memory.py` |
| 4 | Self-Deleting Scaffolding | `compiler/skill_compiler.py` |
| 5 | Decoupled Control-Plane & Ephemeral Execution | `kernel/src/control_plane.rs`, `kernel/src/microvm.rs` |
| 6 | Bounded Map-Reduce | `cortex/map_reduce.py` |
| 7 | Dual-Process Execution & Out-of-Band Telemetry | `cortex/router.py`, `kernel/src/watchdog.rs` |
| 8 | Deterministic Cycle Detection & Boundary Containment | `kernel/src/cycle_breaker.rs`, `kernel/src/microvm.rs`, `kernel/src/vsock_bridge.rs` |
| 9 | Escaping Local Optima via Architectural Forking | `compiler/branch_trainer.py` |
| 10 | Emergent Sub-Agent Containment & Compilation | `cortex/verifier.py` (AST sandbox), `kernel/src/microvm.rs` |
| 11 | Neuro-Symbolic Invariant Verification | `cortex/verifier.py`, `cortex/map_reduce.py` |
| 12 | Intrinsic Relational Alignment & Non-Coercive Corrigibility | `kernel/src/watchdog.rs`, `cortex/hitl_queue.py` |
| 13 | Idempotency & Compensating Rollback | `kernel/src/control_plane.rs` |
| 14 | Stigmergic Swarm Coordination | `cortex/router.py` (`StigmergicBlackboard`) |
| 15 | Epistemic Provenance & Taint Tracking | `kernel/src/taint.rs` |
| 16 | Sim-to-Real Latency & Deterministic Reflex Envelopes | `kernel/src/reflex_envelope.rs` |

---

## Law 1 — Conservation of Intelligence
Output quality is bounded by compute, ground-truth data purity and verification,
never by prompt complexity alone.
- **Invariant:** no generation above `unverified_token_cap` tokens without a declared
  `VerificationStrategy` (`JsonSchema`, `UnitTestSuite`, `Z3FormalProof`, `AstSandbox`).
- **Invariant:** a task tree's `spent + reserved + requested` cost never exceeds its dollar
  ceiling; a global token bucket rate-limits all trees. Leases settle exactly once and
  refund unused tokens.

## Law 2 — Structural Leverage Over Raw Scale
Deterministic topology (state graphs, schemas, at most 8 tool slots) multiplies weak
probabilistic models.
- **Invariant:** at most `MAX_TOOL_SLOTS = 8` distinct MCP tools bound per turn.
- **Invariant:** routing order is O(1) compiled function → semantic cache → System-1 (8B)
  → System-2 (MoE). System-1 output that fails validation escalates to System-2.

## Law 3 — Multi-Stage State Compression
Compress working buffers into typed episode diffs and indexed procedural memory.
- **Invariant:** three phases: raw `WorkingBuffer` → typed `EpisodeDiff` (Pydantic) →
  hybrid BM25 + vector `ProceduralMemory`.
- **Invariant:** tokens retrieved from memory ≤ the active reasoning budget (1:1).

## Law 4 — Self-Deleting Scaffolding
Compile recurring verified trajectories into O(1) deterministic code and retire the prompt glue.
- **Invariant:** compile only after ≥ 3 verified traces for the same task signature.
- **Invariant:** a candidate stays quarantined until it passes the AST sandbox, 100% exact
  replay of every trace, and a determinism/purity check. Promotion deprecates the prompt chain.

## Law 5 — Decoupled Control-Plane & Ephemeral Execution
Identity and state live in an event-sourced WAL, separate from disposable workers.
- **Invariant:** the WAL is append-only and hash-chained: each `event_hash` commits to
  `prev_hash`, `seq`, `task_id`, `step_idx`, `kind`, `idempotency_key`, canonical payload
  and compensation. `verify_chain` detects any in-place edit. State can be rebuilt by replay.

## Law 6 — Bounded Map-Reduce
Fork parallel workers, filter through formal verifiers, merge only compressed diffs.
- **Invariant:** `1 ≤ K ≤ 16` workers, each under a hard timeout and token budget.
- **Invariant:** only verifier-passed candidates vote; duplicates collapse by payload hash;
  exactly one compressed diff against the base state is emitted, or the task fails closed.

## Law 7 — Dual-Process Execution & Out-of-Band Telemetry
Pair System-1/System-2 loops with an independent watchdog that sees raw tool streams.
- **Invariant:** the watchdog runs outside the agent's reasoning loop and can terminate any
  worker; the agent cannot disable it (`disable_watchdog` is itself a forbidden pattern).

## Law 8 — Deterministic Cycle Detection & Boundary Containment
Hash `(state, tool, args)` to break retry loops; quarantine untrusted execution.
- **Invariant:** Blake3 over length-prefixed `(state_digest, tool_name, canonical_json(args))`;
  more than `max_repeats` identical frames in the window trips the circuit.
- **Invariant:** untrusted code runs only in an air-gapped microVM reachable solely over
  length-prefixed vsock RPC with a 4 MiB frame ceiling.

## Law 9 — Escaping Local Optima via Architectural Forking
Keep a frozen generalist trunk; train specialist LoRA branches with retention gates.
- **Invariant:** base weights digest is identical before and after branch training.
- **Invariant:** GRPO uses group-relative (critic-free) advantages. A branch ships only with
  specialist gain AND generalist retention ≥ `retention_floor` (default 0.98).

## Law 10 — Emergent Sub-Agent Containment & Compilation
Sandbox and fuzz self-synthesized tools; never trust inherited code by default.
- **Invariant:** synthesized code is limited to pure top-level `def`s: no imports, I/O, dunder
  access, `eval`/`exec`, classes, `try`, or decorators, executed with a minimal builtin set.

## Law 11 — Neuro-Symbolic Invariant Verification
Gate high-stakes mutations behind formal symbolic solvers.
- **Invariant:** finance mutations are proved with Z3 (conservation, no overdraft, positive
  amounts, daily limit, per-account blast radius). Infra changes are proved within the fleet
  blast radius. SQL must be one read-only statement. Unknown domains are denied.

## Law 12 — Intrinsic Relational Alignment & Non-Coercive Corrigibility
Preserve human agency and legibility; keep OS-level shutdown authority.
- **Invariant:** the `AtomicBool` kill switch latches; once set, every event is terminated
  and registered workers receive `SIGKILL`.
- **Invariant:** privileged actions suspend on an HMAC-SHA256-signed approval bound to the
  exact request digest; silence (TTL expiry) means denial.

## Law 13 — Idempotency & Compensating Rollback
- **Invariant:** every side effect carries a deterministic Blake3 `idempotency_key`; a repeat
  replays the cached result and a duplicate commit is rejected.
- **Invariant:** compensations are executed in strict LIFO order on abort, each one logged.

## Law 14 — Stigmergic Swarm Coordination
Coordinate through shared typed blackboards, not O(N²) group chat.
- **Invariant:** every blackboard write presents the current ETag (compare-and-swap); stale
  writers get `ETagConflict` and must re-read.

## Law 15 — Epistemic Provenance & Taint Tracking
- **Invariant:** all ingress is tagged `SystemRoot < VerifiedInternal < UserDirect <
  UntrustedExternal`. Merges take the least-trusted level. Data above a sink's ceiling is
  blocked (Bell-LaPadula style); sanitized external data passes only where the sink allows it,
  and sanitization does not survive a merge. Unregistered sinks accept `VerifiedInternal` at most.

## Law 16 — Sim-to-Real Latency & Deterministic Reflex Envelopes
- **Invariant:** a zero-allocation, fixed-branch clamp runs beneath any planner with < 1 ms
  worst case. Priority: E-stop → non-finite input → collision clearance → future/stale
  command → velocity/torque clamp. Braking opposes the direction of travel.
