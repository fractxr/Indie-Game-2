# aegis-16-core

A hybrid Rust + Python autonomous-agent runtime governed by the 16 Time-Invariant Systems
Laws (`docs/UNIVERSAL_CANON.md`). The Rust kernel (`kernel/`, exposed to Python as
`aegis_kernel.PyAegisKernel`) holds the deterministic control-plane invariants; the Python
cortex (`cortex/`) and compiler (`compiler/`) hold routing, memory, verification and
self-improvement. See `CLAUDE.md` for the layout and rules.

## Quick start
```bash
./scripts/verify_aegis.sh   # secret scan → cargo test + clippy → maturin → ruff/mypy → pytest
```
Requirements: Rust ≥ 1.85, Python ≥ 3.11. The script creates `.venv` and installs the
Python toolchain on first run.

```python
import aegis_kernel as ak
k = ak.PyAegisKernel(unverified_token_cap=4096)
k.register_task_tree("tree", budget_limit_micros=1_000_000)
lease = k.request_permit("tree", "system2-moe", 3000, 3000, 50_000, verification="z3")
```

## What is real and what is a stand-in
Everything below runs and is tested in CI, except where marked.

| Component | Status |
|-----------|--------|
| Governor, WAL hash chain, idempotency, saga undo, cycle breaker, taint lattice, reflex envelope | Real, fully tested in Rust and through PyO3. |
| Watchdog kill switch | Real. A test SIGKILLs an actual child process. |
| vsock framing & RPC | Real framing and request/response, tested over Unix socket pairs. The `AF_VSOCK` connector is real code but is only tested for a clean failure, since containers have no `vhost_vsock`. |
| Firecracker microVMs | **Partly a stand-in.** Spec validation (air gap, CID, resources, read-only rootfs) and config rendering are real and tested. `FirecrackerBackend` spawns the real binary but needs `/dev/kvm`, and its `exec` is not wired to a guest agent yet. Tests use `InProcessBackend`, which enforces the same lifecycle rules. |
| Z3 verifier, SQL gate, AST sandbox | Real (Z3 proves each invariant by refuting its negation). The AST sandbox is defence in depth, not process isolation. |
| Router model tiers | **Stand-ins.** System-1/System-2 are `ModelBackend` protocols; tests use fakes. The semantic cache uses a deterministic hashed embedding; swap in a real embedding model. |
| Procedural memory | Real BM25 + hashed-vector hybrid; token counts are a 4-chars-per-token estimate. |
| HITL queue | Real async suspension and HMAC-SHA256 sign-off with replay, digest and expiry checks. |
| Skill compiler | Real quarantine pipeline; the code synthesizer is a protocol (an LLM in production, a fake in tests). |
| GRPO / LoRA branch trainer | **Math and gates are real** (advantages, clipped surrogate, KL, frozen-trunk check, retention floor). Gradient steps are delegated to a `LoRABackend` protocol; no model is trained in CI. |

`docs/BOOK_SYLLABUS.md` (the 5-volume manual syllabus) is referenced in the plan but not yet
included, because its content has not been provided.
