#!/usr/bin/env bash
# Deterministic DOPE v3 LaTeX build & strict publication QA gate for docs/xsr-whitepaper.pdf
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd -P)"
PAPER_DIR="${ROOT}/docs/paper"
OUT_PDF="${ROOT}/docs/xsr-whitepaper.pdf"

cd "${PAPER_DIR}"

# Deterministic PDF timestamp from last git commit
export SOURCE_DATE_EPOCH="$(git -C "${ROOT}" log -1 --format=%ct 2>/dev/null || date +%s)"
export FORCE_SOURCE_DATE=1

rm -f paper.aux paper.bbl paper.blg paper.log paper.out paper.pdf

pdflatex -interaction=nonstopmode -halt-on-error paper.tex >/tmp/xsr_tex_1.log
bibtex paper >/tmp/xsr_bibtex.log
pdflatex -interaction=nonstopmode -halt-on-error paper.tex >/tmp/xsr_tex_2.log
pdflatex -interaction=nonstopmode -halt-on-error paper.tex >/tmp/xsr_tex_3.log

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
if ! pdftotext -f 1 -l 1 paper.pdf - | grep -q "Figure 1"; then
  echo "FAIL: Figure 1 caption missing on page 1" >&2
  exit 1
fi
if pdffonts paper.pdf | awk 'NR>2 {print $2}' | grep -qi "Type 3"; then
  echo "FAIL: Type 3 bitmap font detected in paper.pdf" >&2
  exit 1
fi

cp paper.pdf "${OUT_PDF}"
PAGES="$(pdfinfo "${OUT_PDF}" | awk '/^Pages:/ {print $2}')"
SIZE_KB="$(du -k "${OUT_PDF}" | awk '{print $1}')"
echo "OK: Built ${OUT_PDF} (${PAGES} pages, ${SIZE_KB} KB, 0 overfull hbox, 0 undefined refs, Type-1 fonts verified, Figure 1 on page 1)"
