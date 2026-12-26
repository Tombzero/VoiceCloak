#!/usr/bin/env bash
# Use an isolated environment by default. A compatible prebuilt venv can be reused.
set -euo pipefail
cd "$(dirname "$0")"
export MPLBACKEND=Agg PYTHONUTF8=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
PY="${VOICECLOAK_PYTHON:-python3.12}"
if [[ ! -x .venv/bin/python ]]; then
    if ! command -v "$PY" >/dev/null; then PY=python3; fi
    "$PY" -c 'import sys; assert sys.version_info[:2]==(3,12), "Install Python 3.12 and python3.12-venv"'
    if [[ "${VOICECLOAK_ISOLATE:-0}" != 1 ]] && "$PY" -c 'import torch,torchaudio; assert all(m.__version__.split("+")[0]=="2.8.0" for m in (torch,torchaudio)) and torch.cuda.is_available()' 2>/dev/null; then
        "$PY" -m venv --system-site-packages .venv
    else
        "$PY" -m venv .venv
    fi
fi
py=.venv/bin/python
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,memory.free,driver_version --format=csv
fi
if [[ ! -f assets/models/diffvc.pt ]]; then
    "$py" protocol.py install "${VOICECLOAK_ASSETS:-../VoiceCloak-assets.zip}"
else
    "$py" protocol.py verify
fi
if ! "$py" -c 'import torch,torchaudio; assert all(m.__version__.split("+")[0]=="2.8.0" for m in (torch,torchaudio)) and torch.version.cuda' 2>/dev/null; then
    "$py" -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}" --upgrade --force-reinstall
fi
"$py" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable. Check the driver, GPU allocation and container GPU access.")
print(torch.cuda.get_device_name(),torch.__version__)
for dtype in (torch.float32,torch.float16):
    x=torch.ones(64,64,device='cuda',dtype=dtype)
    if float((x@x)[0,0])!=64: raise SystemExit("GPU test failed")
PY
if ! cmp -s requirements.txt .venv/voicecloak-installed.txt; then
    "$py" -m pip install -r requirements.txt
    "$py" -m pip check
    cp requirements.txt .venv/voicecloak-installed.txt
fi
"$py" -c 'import run; from panel import device; assert device=="cuda"'
if [[ $# -eq 0 ]]; then
    exec "$py" app.py --port "${PORT:-8765}"
elif [[ $1 == run ]]; then
    shift
    exec "$py" -u run.py --require-cuda "$@"
else
    echo "Use bash deploy-t4.sh [run --job NAME --mode full --batch auto]" >&2
    exit 2
fi
