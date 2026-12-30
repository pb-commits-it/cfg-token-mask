#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${VIRTUAL_ENV:-}" && -d "$ROOT/.venv" ]]; then
  export VIRTUAL_ENV="$ROOT/.venv"
fi
export PATH="${VIRTUAL_ENV:+$VIRTUAL_ENV/bin:}$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
cd "$ROOT"

rustc --version
cargo clippy --version
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked --release
cargo bench --locked --bench step_latency -- --test
cargo run --release --locked -p cfg-mask-cli -- conformance --suite tests/fixtures/json_schema_draft2020_12.json

if [[ "${SKIP_PYTHON:-0}" != "1" ]]; then
  for tool in python3 maturin pytest; do
    if ! command -v "$tool" >/dev/null 2>&1; then
      echo "error: required Python verification tool '$tool' not found (set SKIP_PYTHON=1 for Rust-only verification)" >&2
      exit 1
    fi
  done
  if [[ -z "${VIRTUAL_ENV:-}" && -z "${CONDA_PREFIX:-}" ]]; then
    echo "error: activate a Python virtualenv (VIRTUAL_ENV) for 'maturin develop', or set SKIP_PYTHON=1" >&2
    exit 1
  fi
  maturin develop --release --locked -m crates/cfg-mask-py/Cargo.toml
  pytest python/tests -v
  CUDA_VISIBLE_DEVICES="" python3 benchmarks/optional_gpu_decode.py \
    --dry-run-cpu --vocab-size 32000 --steps 200 --json >/dev/null
fi

if [[ "${RUN_SECURITY_CHECKS:-0}" == "1" ]]; then
  for tool in gitleaks cargo-audit; do
    if ! command -v "$tool" >/dev/null 2>&1; then
      echo "error: required offline security tool '$tool' not found" >&2
      exit 1
    fi
  done
  if [[ -e "$ROOT/.git" ]]; then
    gitleaks git --redact --exit-code 1 --no-banner .
  fi
  gitleaks dir --redact --exit-code 1 --no-banner .
  cargo-audit audit --no-fetch --file Cargo.lock
  if command -v cargo-deny >/dev/null 2>&1 && [[ -f "$ROOT/deny.toml" ]]; then
    cargo-deny check --offline
  fi
fi
