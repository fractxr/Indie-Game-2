#!/usr/bin/env bash
# AEGIS-16 single CI gate. Exit code 0 means every gate passed; any failure aborts.
#   1. secret scan   2. cargo test (+ clippy -D warnings)   3. maturin develop --release
#   4. ruff lint + format check, mypy --strict   5. pytest -v tests/
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

fail() { echo "ERROR: $*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || fail "required tool '$1' not found on PATH"; }

need cargo
need python3

# maturin develop needs a virtualenv; create/reuse .venv unless one is already active.
if [[ -z "${VIRTUAL_ENV:-}" && -z "${CONDA_PREFIX:-}" ]]; then
  if [[ ! -x .venv/bin/python ]]; then
    echo "==> Creating .venv"
    python3 -m venv .venv
  fi
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
if ! python -c "import maturin, pytest, pytest_asyncio, ruff, mypy, pydantic, z3, httpx" >/dev/null 2>&1; then
  echo "==> Installing Python toolchain into ${VIRTUAL_ENV:-$CONDA_PREFIX}"
  python -m pip install -q --upgrade pip
  python -m pip install -q "pydantic>=2.10" "z3-solver>=4.13" "httpx>=0.27" \
    "maturin>=1.7,<2.0" "pytest>=8.0" "pytest-asyncio>=0.24" "ruff>=0.6" "mypy>=1.11"
fi
need maturin
need ruff
need mypy
need pytest

echo "==> [1/5] Scanning for secrets and private keys..."
SECRET_RE='(sk-ant-[A-Za-z0-9_-]{8,}|sk-proj-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{35}|gh[pousr]_[0-9A-Za-z]{36}|AKIA[0-9A-Z]{16}|-----BEGIN ([A-Z]+ )?PRIVATE KEY-----)'
if grep -rInE "$SECRET_RE" \
    --exclude-dir=.git --exclude-dir=.venv --exclude-dir=target \
    --exclude-dir=.mypy_cache --exclude-dir=.ruff_cache --exclude-dir=.pytest_cache \
    --exclude=verify_aegis.sh . ; then
  fail "secret or private key detected (see matches above)"
fi
echo "    no secrets found"

echo "==> [2/5] Rust kernel: cargo test + clippy..."
cargo test --manifest-path kernel/Cargo.toml
cargo clippy --manifest-path kernel/Cargo.toml --all-targets -- -D warnings

echo "==> [3/5] Building PyO3 extension (maturin develop --release)..."
maturin develop --release --quiet
python -c "import aegis_kernel; print('    aegis_kernel', aegis_kernel.__version__, 'imported')"

echo "==> [4/5] Python lint & types (ruff, mypy --strict)..."
ruff check cortex compiler tests
ruff format --check cortex compiler tests
mypy

echo "==> [5/5] pytest -v tests/ ..."
pytest -v tests/

echo "==> [PASS] All AEGIS-16 verification gates succeeded."
