#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PAPER_DIR="$(cd "${SCRIPT_DIR}/../docs/paper" && pwd)"

cd "${PAPER_DIR}"
mkdir -p build

for pass in 1 2 3; do
  xelatex -interaction=nonstopmode -output-directory=build main.tex >/dev/null
  if [ "$pass" -ge 2 ] && ! grep -q "Rerun to get cross-references right" build/main.log; then
    break
  fi
done

cp build/main.pdf main.pdf
echo "Built: ${PAPER_DIR}/main.pdf"
