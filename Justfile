PY := "/home/ubuntu/jsr/.venv/bin/python"
XSR_DATA := "/mnt/xbabe3-external/xsr"
JSR_DATA := "/mnt/xbabe3-external/jsr"

default:
    @just --list

fmt:
    cargo fmt --all

fmt-check:
    cargo fmt --all --check

clippy:
    cargo clippy --workspace --all-targets -- -D warnings

test-rust:
    cargo test --workspace

test-py:
    PYTHONPATH=python/xsr {{PY}} -m pytest python/xsr/tests -v

check: fmt-check clippy test-rust test-py

prep-cache:
    PYTHONPATH=python/xsr JSR_DATA={{JSR_DATA}} XSR_DATA={{XSR_DATA}} {{PY}} -m xsr.prep_cache

train-vocos:
    PYTHONPATH=python/xsr JSR_DATA={{JSR_DATA}} XSR_DATA={{XSR_DATA}} {{PY}} -m xsr.train_vocoder --out {{XSR_DATA}}/runs/vocos_s_libri460

train-d0:
    PYTHONPATH=python/xsr JSR_DATA={{JSR_DATA}} XSR_DATA={{XSR_DATA}} {{PY}} -m xsr.train_acoustic --preset XSR_S_MR --d0-speaker --steps 2000 --out {{XSR_DATA}}/runs/d0_overfit

train-acoustic:
    PYTHONPATH=python/xsr JSR_DATA={{JSR_DATA}} XSR_DATA={{XSR_DATA}} {{PY}} -m xsr.train_acoustic --preset XSR_S_MR --out {{XSR_DATA}}/runs/acoustic_s_mr_libri460

train-e2e:
    PYTHONPATH=python/xsr JSR_DATA={{JSR_DATA}} XSR_DATA={{XSR_DATA}} {{PY}} -m xsr.train_e2e --out {{XSR_DATA}}/runs/e2e_s_mr_libri460

bench-rust bundle:
    cargo run --release -p xsr-cli -- bench --model {{bundle}} --dual-stream

paper-data:
    python3 scripts/build_paper_data.py

paper: paper-data
    ./docs/paper/build.sh

# --- web/ (TypeScript, Node >= 26): release figures and static leaderboard page ---

# Build docs/plots/v6/*.{svg,pdf} and docs/leaderboard/index.html from the compiled leaderboard.
# Fails closed (non-zero exit, nothing written) unless the leaderboard carries the pinned /v3 formula
# and at least one ranked xsr_v6_* row.
figures:
    cd web && node src/cli.ts build --pdf

# Typecheck and run the web/ test suite.
test-web:
    cd web && node node_modules/typescript/bin/tsc --noEmit
    cd web && node --test tests/*.test.ts
