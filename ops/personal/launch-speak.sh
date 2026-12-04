#!/usr/bin/env bash
# Launch interactive colorful XSR TTS TUI — exact TTS twin of `~/jsr/ops/personal/launch-mic.sh`.
# Run directly from Terminal (a capture proxy removes the required TTY).
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd -P)

# Locate native release `xsr` binary (supports macOS aarch64, Linux x86_64, or custom XSR_BIN).
binary="${XSR_BIN:-}"
if [[ -z "${binary}" ]]; then
  for cand in \
    "${repo}/target/aarch64-apple-darwin/release/xsr" \
    "${repo}/target/release/xsr" \
    "${HOME}/.local/bin/xsr" \
    "/mnt/xbabe3-external/xsr/cargo-target/release/xsr" \
    "${HOME}/xsr-work/repo/target/release/xsr"; do
    if [[ -x "${cand}" ]]; then
      binary="${cand}"
      break
    fi
  done
fi
[[ -n "${binary}" && "${binary}" == /* && -x "${binary}" ]] || {
  echo "Build first: cargo build --release -p xsr-cli (or set absolute XSR_BIN)" >&2
  exit 1
}

for arg in "$@"; do
  [[ "${arg}" != "--" ]] || break
  if [[ "${arg}" == "--help" || "${arg}" == "-h" ]]; then
    exec "${binary}" tui "$@"
  fi
done

# Locate INT8 model bundle (explicit --model, $XSR_MODEL, or verified local defaults).
model="${XSR_MODEL:-}"
forward=()
while (($#)); do
  case "$1" in
    --model)
      (($# >= 2)) || { echo "--model requires an absolute directory" >&2; exit 2; }
      model="$2"; shift 2 ;;
    --model=*)
      model="${1#*=}"; shift ;;
    --)
      forward+=("$@"); break ;;
    *)
      forward+=("$1"); shift ;;
  esac
done

if [[ -z "${model}" ]]; then
  for cand in \
    "${HOME}/.local/share/xsr/model" \
    "${HOME}/xsr-work/bundles/latest_int8" \
    "/mnt/xbabe3-external/xsr/bundles/latest_int8" \
    "${HOME}/xsr-work/bundles/d0_int8" \
    "/mnt/xbabe3-external/xsr/bundles/d0_int8"; do
    if [[ -f "${cand}/MANIFEST.json" ]]; then
      model="${cand}"
      break
    fi
  done
fi

[[ -n "${model}" && "${model}" == /* && -f "${model}/MANIFEST.json" ]] || {
  echo "No verified xsr.bundle/v1 found. Export one or pass --model /abs/path/to/bundle" >&2
  exit 1
}

[[ -t 0 && -t 1 ]] || {
  echo "Run this launcher directly in Terminal, without piping its output." >&2
  exit 1
}

"${binary}" verify --model "${model}" >/dev/null
printf 'Executable : %s\nModel      : %s\n' "${binary}" "${model}" >&2
exec "${binary}" tui --model "${model}" ${forward[@]+"${forward[@]}"}
