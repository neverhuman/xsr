#!/usr/bin/env bash
# Download & verify the released XSR v2.0.0 48 kHz hybrid TTS bundle (and optionally the pre-built
# macOS Apple Silicon or Linux x86_64 release binary) from GitHub Releases (`neverhuman/xsr`).
#
# Usage:
#   ./ops/personal/install-release.sh              # downloads v2.0.0 bundle -> ~/.local/share/xsr/model-v2
#   ./ops/personal/install-release.sh --with-bin   # also installs pre-built `xsr` binary -> ~/.local/bin/xsr
#   XSR_RELEASE_TAG=v2.0.0 ./ops/personal/install-release.sh
set -euo pipefail

REPO="${XSR_REPO:-neverhuman/xsr}"
TAG="${XSR_RELEASE_TAG:-v2.0.0}"
MODEL_DIR="${XSR_INSTALL_MODEL_DIR:-}"
BIN_DIR="${XSR_INSTALL_BIN_DIR:-${HOME}/.local/bin}"
WITH_BIN=0

while (($#)); do
  case "$1" in
    --with-bin) WITH_BIN=1; shift ;;
    --tag) TAG="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --bin-dir) BIN_DIR="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--with-bin] [--tag v1.1.0] [--model-dir DIR] [--bin-dir DIR]"
      exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

case "${TAG}" in
  v2.*) default_model_dir="${HOME}/.local/share/xsr/model-v2" ;;
  *) default_model_dir="${HOME}/.local/share/xsr/model" ;;
esac
MODEL_DIR="${MODEL_DIR:-${default_model_dir}}"

BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
BUNDLE_TAR="xsr-s-mr-${TAG}-int8-bundle.tar.gz"

_download() {
  local asset="$1"
  local dst="$2"
  if command -v curl >/dev/null 2>&1; then
    if curl -fsSL --retry 3 -o "${dst}" "${BASE_URL}/${asset}"; then
      return 0
    fi
  fi
  if command -v gh >/dev/null 2>&1; then
    gh release download "${TAG}" -R "${REPO}" -p "${asset}" -O "${dst}" --clobber
    return 0
  fi
  echo "Failed to download ${BASE_URL}/${asset} (install curl or gh)" >&2
  return 1
}

TMPDIR_DL="$(mktemp -d)"
trap 'rm -rf "${TMPDIR_DL}"' EXIT

_download SHA256SUMS.txt "${TMPDIR_DL}/SHA256SUMS.txt"
_verify_download() {
  local expected
  expected="$(awk -v name="$1" '$2 == name || $2 == "*" name {print $1}' "${TMPDIR_DL}/SHA256SUMS.txt")"
  if [[ ! "${expected}" =~ ^[0-9a-fA-F]{64}$ ]]; then
    echo "Missing checksum for $1" >&2
    return 1
  fi
  if command -v sha256sum >/dev/null 2>&1; then
    (cd "${TMPDIR_DL}" && printf '%s  %s\n' "${expected}" "$1" | sha256sum -c -)
  else
    (cd "${TMPDIR_DL}" && printf '%s  %s\n' "${expected}" "$1" | shasum -a 256 -c -)
  fi
}

echo "[xsr-install] Downloading ${BUNDLE_TAR} (${REPO} @ ${TAG})..."
_download "${BUNDLE_TAR}" "${TMPDIR_DL}/${BUNDLE_TAR}"
_verify_download "${BUNDLE_TAR}"

mkdir -p "${MODEL_DIR}"
rm -rf "${MODEL_DIR}.next"
mkdir -p "${MODEL_DIR}.next"
tar -xzf "${TMPDIR_DL}/${BUNDLE_TAR}" -C "${MODEL_DIR}.next"
# Flatten single top-level directory if present
if [ ! -f "${MODEL_DIR}.next/MANIFEST.json" ]; then
  inner="$(find "${MODEL_DIR}.next" -maxdepth 2 -name MANIFEST.json -print -quit || true)"
  if [ -n "${inner}" ]; then
    inner_dir="$(dirname "${inner}")"
    mv "${inner_dir}"/* "${MODEL_DIR}.next/"
  fi
fi

if [ "${WITH_BIN}" = "1" ]; then
  OS="$(uname -s)"
  ARCH="$(uname -m)"
  if [ "${OS}" = "Darwin" ] && [ "${ARCH}" = "arm64" ]; then
    BIN_TAR="xsr-${TAG}-aarch64-apple-darwin.tar.gz"
  elif [ "${OS}" = "Linux" ] && [ "${ARCH}" = "x86_64" ]; then
    BIN_TAR="xsr-${TAG}-x86_64-unknown-linux-gnu.tar.gz"
  else
    echo "[xsr-install] No pre-built binary for ${OS}/${ARCH}; build locally with: cargo build --release -p xsr-cli" >&2
    BIN_TAR=""
  fi
  if [ -n "${BIN_TAR}" ]; then
    echo "[xsr-install] Downloading ${BIN_TAR}..."
    _download "${BIN_TAR}" "${TMPDIR_DL}/${BIN_TAR}"
    _verify_download "${BIN_TAR}"
    mkdir -p "${BIN_DIR}"
    tar -xzf "${TMPDIR_DL}/${BIN_TAR}" -C "${BIN_DIR}"
    chmod +x "${BIN_DIR}/xsr"
    echo "[xsr-install] Installed binary -> ${BIN_DIR}/xsr"
  fi
fi

# Verify bundle integrity if an xsr binary is already available
repo_root="$(cd "$(dirname "$0")/../.." && pwd -P)"
XSR_BIN=""
for cand in \
  "${BIN_DIR}/xsr" \
  "${repo_root}/target/aarch64-apple-darwin/release/xsr" \
  "${repo_root}/target/release/xsr" \
  "/mnt/xbabe3-external/xsr/cargo-target/release/xsr"; do
  if [ -x "${cand}" ]; then
    XSR_BIN="${cand}"
    break
  fi
done

if [ -n "${XSR_BIN}" ]; then
  "${XSR_BIN}" verify --model "${MODEL_DIR}.next"
fi

if [ ! -f "${MODEL_DIR}.next/MANIFEST.json" ]; then
  echo "Archive has no bundle manifest" >&2
  exit 1
fi
rm -rf "${MODEL_DIR}"
mv "${MODEL_DIR}.next" "${MODEL_DIR}"
echo "[xsr-install] Installed INT8 bundle -> ${MODEL_DIR}"

echo ""
echo "[xsr-install] Ready! Launch the colorful pure-Rust TTS TUI with:"
echo "  ${repo_root}/ops/personal/launch-speak.sh"
