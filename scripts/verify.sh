#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${VIRTUAL_ENV:-}" && -d "$ROOT/.venv" ]]; then
  export VIRTUAL_ENV="$ROOT/.venv"
fi
export PATH="${VIRTUAL_ENV:+$VIRTUAL_ENV/bin:}$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
cd "$ROOT"

TMP_WORK="$(mktemp -d)"
cleanup() {
  rm -rf "$TMP_WORK"
}
trap cleanup EXIT

rustc --version
cargo clippy --version
cargo fmt --all -- --check

if cargo +1.85.0 --version >/dev/null 2>&1; then
  cargo +1.85.0 check --workspace --all-targets --offline --locked
else
  echo "note: rustc 1.85.0 toolchain not installed locally; skipping MSRV check" >&2
fi

cargo clippy --workspace --all-targets --offline --locked -- -D warnings
cargo test --workspace --offline --locked --release
cargo bench --offline --locked --bench step_latency -- --test
cargo run --release --offline --locked -p cfg-mask-cli -- conformance --suite tests/fixtures/json_schema_draft2020_12.json

# CLI explain smoke check
EXPLAIN_SCHEMA="$TMP_WORK/explain_smoke.json"
cat >"$EXPLAIN_SCHEMA" <<'EOF'
{"type":"object","properties":{"id":{"type":"integer","minimum":1,"maximum":100,"multipleOf":5},"tag":{"oneOf":[{"const":"a"},{"type":"string","maxLength":2}]}},"required":["id","tag"],"additionalProperties":false}
EOF
EXPLAIN_OUT="$TMP_WORK/explain.json"
cargo run --release --offline --locked -p cfg-mask-cli -- explain \
  --synthetic-vocab 4096 --schema "$EXPLAIN_SCHEMA" --top-tokens 4 --json >"$EXPLAIN_OUT"
if ! grep -q '"ok": true' "$EXPLAIN_OUT"; then
  echo "error: CLI explain smoke check did not report ok=true" >&2
  exit 1
fi

# CLI 128K benchmark smoke + optional load-aware latency guard (ENFORCE_LATENCY_GUARD=1)
LOAD_1M="unknown"
if [[ -r /proc/loadavg ]]; then
  LOAD_1M="$(awk '{print $1}' /proc/loadavg)"
elif command -v uptime >/dev/null 2>&1; then
  LOAD_1M="$(uptime | sed -E 's/.*load averages?:[[:space:]]*([0-9.]+).*/\1/')"
fi
echo "verify: host 1-min load average = ${LOAD_1M}"

BENCH_ARGS=(bench --synthetic-vocab 128000 --steps 2000 --seed 42 --speculative --json)
if [[ "${ENFORCE_LATENCY_GUARD:-0}" == "1" ]]; then
  BENCH_ARGS+=(--max-p50-us "${MAX_P50_US:-35.0}")
fi
cargo run --release --offline --locked -p cfg-mask-cli -- "${BENCH_ARGS[@]}"

if [[ "${SKIP_PYTHON:-0}" != "1" ]]; then
  if ! command -v python3 >/dev/null 2>&1; then
    echo "error: required tool 'python3' not found (set SKIP_PYTHON=1 for Rust-only verification)" >&2
    exit 1
  fi
  if ! python3 -m pytest --version >/dev/null 2>&1; then
    echo "error: required Python module 'pytest' not found (set SKIP_PYTHON=1 for Rust-only verification)" >&2
    exit 1
  fi

  if command -v maturin >/dev/null 2>&1 && [[ -n "${VIRTUAL_ENV:-}" || -n "${CONDA_PREFIX:-}" ]]; then
    maturin develop --release --offline --locked -m crates/cfg-mask-py/Cargo.toml
    python3 -m pytest -p no:cacheprovider python/tests -v
    CUDA_VISIBLE_DEVICES="" python3 benchmarks/optional_gpu_decode.py \
      --dry-run-cpu --vocab-size 32000 --steps 200 --json >/dev/null
  else
    # Deterministic offline ABI3 shared-library staging without maturin or network access
    cargo build --release --offline --locked -p cfg-mask-py
    PY_STAGE="$TMP_WORK/py_stage"
    mkdir -p "$PY_STAGE"
    if [[ -f "$CARGO_TARGET_DIR/release/libcfg_token_mask.so" ]]; then
      cp "$CARGO_TARGET_DIR/release/libcfg_token_mask.so" "$PY_STAGE/cfg_token_mask.abi3.so"
    elif [[ -f "$CARGO_TARGET_DIR/release/libcfg_token_mask.dylib" ]]; then
      cp "$CARGO_TARGET_DIR/release/libcfg_token_mask.dylib" "$PY_STAGE/cfg_token_mask.abi3.so"
    else
      echo "error: built cfg-mask-py shared library not found under $CARGO_TARGET_DIR/release" >&2
      exit 1
    fi
    PYTHONPATH="$PY_STAGE${PYTHONPATH:+:$PYTHONPATH}" \
      python3 -m pytest -p no:cacheprovider python/tests -v
    PYTHONPATH="$PY_STAGE${PYTHONPATH:+:$PYTHONPATH}" CUDA_VISIBLE_DEVICES="" \
      python3 benchmarks/optional_gpu_decode.py \
      --dry-run-cpu --vocab-size 32000 --steps 200 --json >/dev/null
  fi
fi

# Optional offline secret and advisory scanners (gitleaks, cargo-audit, cargo-deny) run when explicitly enabled via RUN_SECURITY_CHECKS=1 (fail closed if absent).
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
