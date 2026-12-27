#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PAPER_DIR="$(cd "${SCRIPT_DIR}/../docs/paper" && pwd)"

cd "${PAPER_DIR}"
mkdir -p build

# Communications Physics 模板使用 XeLaTeX + BibTeX (naturemag.bst)
BIBINPUTS=".:${PAPER_DIR}:" latexmk -xelatex -bibtex -interaction=nonstopmode -outdir=build main.tex >/dev/null
cp build/main.pdf main.pdf
echo "Built: ${PAPER_DIR}/main.pdf"

if [[ -f supplementary.tex ]]; then
  BIBINPUTS=".:${PAPER_DIR}:" latexmk -xelatex -bibtex -interaction=nonstopmode -outdir=build supplementary.tex >/dev/null
  cp build/supplementary.pdf supplementary.pdf
  echo "Built: ${PAPER_DIR}/supplementary.pdf"
fi
