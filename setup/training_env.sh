#!/usr/bin/env bash
# Python 3.12 environment for training and for every script marked "GPU". Tested settings of the original runs.
# On Debian and Ubuntu, first: apt-get install git libsndfile1
#   bash setup/training_env.sh        then:  source work/tools/venv/bin/activate
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TOOLS="${DIALECT_ASR_WORK:-$ROOT/work}/tools"
mkdir -p "$TOOLS"
command -v uv >/dev/null || python3 -m pip install -q uv
[ -d "$TOOLS/venv" ] || uv venv "$TOOLS/venv" --python 3.12 --seed      # fairseq2n has no wheel for Python 3.13
PY="$TOOLS/venv/bin/python"
if [ ! -d "$TOOLS/omnilingual-asr" ]; then
    git clone -q https://github.com/facebookresearch/omnilingual-asr.git "$TOOLS/omnilingual-asr"
fi
git -C "$TOOLS/omnilingual-asr" checkout -q 81f51e224ce9e74b02cc2a3eaf21b2d91d743455      # 30 December 2025, the commit used for the paper
uv pip install --python "$PY" -e "$TOOLS/omnilingual-asr"
uv pip install --python "$PY" -r "$ROOT/requirements.txt"
"$PY" -c "import torch, fairseq2; print('torch', torch.__version__, 'fairseq2', fairseq2.__version__, 'cuda', torch.cuda.is_available())"
