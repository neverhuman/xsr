#!/usr/bin/env bash
# Deterministic DOPE v3 LaTeX build & strict publication QA gate for the XSR whitepaper.
#
# One source, two states:
#   PREVIEW  The auto-generated v6 leaderboard files or figures are not all present, so the PDF still
#            contains "[v6 pending]" markers. The build must pass every QA check below, but the tracked
#            release PDF (docs/xsr-whitepaper.pdf) is NOT overwritten. The preview is left at
#            docs/paper/paper.pdf (git-ignored) and copied to XSR_PAPER_OUT if that is set.
#   FINAL    No marker survives. The PDF is copied to docs/xsr-whitepaper.pdf (or XSR_PAPER_OUT).
#
# Environment:
#   XSR_PAPER_OUT=<file.pdf>   also/instead write the built PDF here (parent directory is created)
#   XSR_PAPER_FINAL=1          release gate: fail if any "[v6 pending]" marker or generated input is missing
#   TMPDIR                     where the LaTeX logs go (default /tmp)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd -P)"
PAPER_DIR="${ROOT}/docs/paper"
TRACKED_PDF="${ROOT}/docs/xsr-whitepaper.pdf"
OUT_PDF="${XSR_PAPER_OUT:-}"
FINAL="${XSR_PAPER_FINAL:-0}"
LOG_DIR="${TMPDIR:-/tmp}"
PENDING_MARK='[v6 pending]'

# Inputs written by other tools at release time (benchmarks/v6 validator, speed/energy harness, figure lane).
GENERATED_INPUTS=(
  data/v6_superloss_macros.tex
  data/v6_superloss_table.tex
  data/v6_economics_table.tex
  data/v6_engine_macros.tex
  figures/v6_hero_superloss_speed.pdf
  figures/fig2_v6_physiology_breakdown.pdf
  figures/fig3_v6_energy_economics.pdf
  figures/fig4_v6_ablation_and_sentinel.pdf
)

cd "${PAPER_DIR}"
mkdir -p "${LOG_DIR}"

MISSING=()
for f in "${GENERATED_INPUTS[@]}"; do
  [[ -f "${f}" ]] || MISSING+=("${f}")
done
if [[ "${FINAL}" == "1" && "${#MISSING[@]}" -gt 0 ]]; then
  echo "FAIL: XSR_PAPER_FINAL=1 but generated inputs are missing:" >&2
  printf '  docs/paper/%s\n' "${MISSING[@]}" >&2
  exit 1
fi
if [[ "${FINAL}" == "1" ]]; then
  # RT-64: Final whitepaper requires every human reference (including in-domain Jenny) to be
  # waveform-measured and ranked under --strict --require-ranked-humans.
  if ! python3 "${ROOT}/benchmarks/v6/validate_benchmarks.py" --strict --require-ranked-humans --check >/dev/null; then
    echo "FAIL: XSR_PAPER_FINAL=1 requires benchmarks/v6/validate_benchmarks.py --strict --require-ranked-humans --check to pass" >&2
    exit 1
  fi
fi

# Deterministic PDF timestamp from last git commit
export SOURCE_DATE_EPOCH="$(git -C "${ROOT}" log -1 --format=%ct 2>/dev/null || date +%s)"
export FORCE_SOURCE_DATE=1

rm -f paper.aux paper.bbl paper.blg paper.log paper.out paper.pdf

pdflatex -interaction=nonstopmode -halt-on-error paper.tex >"${LOG_DIR}/xsr_tex_1.log"
bibtex paper >"${LOG_DIR}/xsr_bibtex.log"
pdflatex -interaction=nonstopmode -halt-on-error paper.tex >"${LOG_DIR}/xsr_tex_2.log"
pdflatex -interaction=nonstopmode -halt-on-error paper.tex >"${LOG_DIR}/xsr_tex_3.log"

# Strict DOPE v3 publication quality assertions
if grep -E "LaTeX Warning: (Reference|Citation).*undefined|There were undefined references|There were multiply-defined labels" paper.log; then
  echo "FAIL: undefined references or citations in paper.log" >&2
  exit 1
fi
if grep -E "Overfull \\\\hbox" paper.log; then
  echo "FAIL: overfull hbox warnings detected in paper.log" >&2
  exit 1
fi
if grep -q "??" <(pdftotext paper.pdf -); then
  echo "FAIL: unresolved placeholder '??' found in compiled PDF" >&2
  exit 1
fi
PAGE1_TXT="$(pdftotext -f 1 -l 1 paper.pdf -)"
if ! grep -q "Figure 1" <<<"${PAGE1_TXT}"; then
  echo "FAIL: Figure 1 caption missing on page 1" >&2
  exit 1
fi
if pdffonts paper.pdf | awk 'NR>2 {print $2}' | grep -qi "Type 3"; then
  echo "FAIL: Type 3 bitmap font detected in paper.pdf" >&2
  exit 1
fi

# grep exits 1 when nothing matches, which is the FINAL state: do not let pipefail turn that into a failure.
PENDING="$(pdftotext paper.pdf - | { grep -o -F "${PENDING_MARK}" || true; } | wc -l | tr -d ' ')"
PAGES="$(pdfinfo paper.pdf | awk '/^Pages:/ {print $2}')"
SIZE_KB="$(du -k paper.pdf | awk '{print $1}')"
QA="0 overfull hbox, 0 undefined refs, Type-1 fonts verified, Figure 1 on page 1"

if [[ "${PENDING}" -gt 0 ]]; then
  if [[ "${FINAL}" == "1" ]]; then
    echo "FAIL: XSR_PAPER_FINAL=1 but ${PENDING} '${PENDING_MARK}' markers remain in the PDF" >&2
    exit 1
  fi
  DEST="${PAPER_DIR}/paper.pdf"
  if [[ -n "${OUT_PDF}" ]]; then
    mkdir -p "$(dirname "${OUT_PDF}")"
    cp paper.pdf "${OUT_PDF}"
    DEST="${OUT_PDF}"
  fi
  echo "OK (PREVIEW): Built ${DEST} (${PAGES} pages, ${SIZE_KB} KB, ${QA}); ${PENDING} '${PENDING_MARK}' markers, ${#MISSING[@]} generated inputs missing. ${TRACKED_PDF} not touched."
  exit 0
fi

DEST="${OUT_PDF:-${TRACKED_PDF}}"
mkdir -p "$(dirname "${DEST}")"
cp paper.pdf "${DEST}"
echo "OK: Built ${DEST} (${PAGES} pages, ${SIZE_KB} KB, ${QA}, 0 pending markers)"
