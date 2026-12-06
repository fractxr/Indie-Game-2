# Coordinator & Multi-Thread Governance (AEGIS-16)

## Mission
Engineer the production-grade hybrid Rust + Python `AEGIS-16` autonomous agent runtime,
governed by the 16 Time-Invariant Systems Laws (`docs/UNIVERSAL_CANON.md`), alongside the
5-Volume Systems Manual.

## 1. Non-negotiable architectural ownership
1. **Rust kernel (`kernel/src/`)** owns all deterministic control-plane invariants: token-bucket
   cost governor (Law 1), event-sourced WAL & idempotency (Laws 5, 13), Blake3 cycle breaker
   (Law 8), taint lattice (Law 15), out-of-band watchdog & non-coercive kill switch (Laws 7, 12),
   Firecracker vsock isolation (Laws 8, 10), and the < 1 ms physical reflex envelope (Law 16).
2. **Python cortex & compiler (`cortex/`, `compiler/`)** own cascading routing & stigmergic
   blackboard (Laws 2, 7, 14), 3-phase memory compression (Law 3), verifier-gated map-reduce
   (Law 6), Z3 neuro-symbolic verification (Law 11), async HITL queue (Law 12), self-deleting
   skill compilation (Law 4) and GRPO LoRA branch forking (Law 9).
3. **Verification gate:** every worker thread must run `./scripts/verify_aegis.sh` and confirm
   exit code 0 before marking a task ready for review or opening a PR.

## 2. Coordinator delegation & non-overlapping scope
- Decompose work into strictly non-overlapping directory/file scopes (`kernel/`, `cortex/`,
  `compiler/`, `tests/`, `docs/`) before running anything in parallel.
- Every work order states the exact target files, acceptance criteria and forbidden paths.
- Integration (`tests/`, `pyproject.toml`, `scripts/`) runs after the scoped threads finish.

## 3. Self-deleting scaffolding & zero bloat
- Prefer deterministic Rust structs, SQL/Z3 checks and O(1) compiled functions over
  multi-step LLM chains.
- Keep active MCP tools ≤ 8 per agent turn.

## 4. Memory & self-correction loop
Claude project memory is not enabled for this project, so this file and `CLAUDE.md` are the
durable record. Append reproducible build quirks, FFI edge cases and user corrections to
"Lessons" below so later threads do not repeat them.

## Lessons
- `cargo test` must not enable `pyo3/extension-module` (the test binary would fail to link
  against libpython). The crate exposes it as an opt-in `extension-module` feature, which
  maturin turns on via `[tool.maturin] features` in the root `pyproject.toml`.
- `maturin develop` refuses to run outside a virtualenv; `verify_aegis.sh` creates `.venv`.
- Firecracker needs `/dev/kvm` and vsock needs `vhost_vsock`; neither exists in CI containers.
  CI exercises the policy/config/framing layers and an in-process backend (see README).
