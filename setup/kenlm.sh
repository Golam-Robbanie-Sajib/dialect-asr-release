#!/usr/bin/env bash
# KenLM with n-gram orders up to 10: the command line tools and the Python module.
#   apt-get install build-essential cmake libboost-all-dev libeigen3-dev zlib1g-dev libbz2-dev liblzma-dev
#   bash setup/kenlm.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TOOLS="${DIALECT_ASR_WORK:-$ROOT/work}/tools"
PY="${PYTHON:-$TOOLS/venv/bin/python}"
mkdir -p "$TOOLS"
[ -d "$TOOLS/kenlm" ] || git clone -q https://github.com/kpu/kenlm "$TOOLS/kenlm"
git -C "$TOOLS/kenlm" checkout -q 38cf695980384b4981b6db552cbd616d79a75855      # the original runs did not record their commit
mkdir -p "$TOOLS/kenlm/build"
cd "$TOOLS/kenlm/build"
cmake .. -DKENLM_MAX_ORDER=10 > /dev/null
make -j "$(nproc)" lmplz build_binary
cd "$TOOLS/kenlm"
MAX_ORDER=10 uv pip install --python "$PY" --no-cache .
