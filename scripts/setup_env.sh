#!/usr/bin/env bash
# Once per HTCondor job: build the venv for BoECalculation on the job's own disk ($HOME).
# /staging has a 5,000-file quota, so the venv must NOT live there. The venv keeps the old name (colas), so the
# notebook kernel "COLAs (venv)" still works.
#
# Version pins (the ones the runs so far used):
#   vLLM 0.17.0 is the first with Qwen3.5. Its torch 2.10 / CUDA 12.8 build works with driver 570 on the CHTC H200s.
#   The nodes have no nvcc, so Qwen3.5's FlashInfer kernels must come prebuilt: flashinfer-cubin, and
#   flashinfer-jit-cache from FlashInfer's cu128 index. Without them vLLM dies asking for nvcc.
#   transformers must stay below 5.
set -euo pipefail

VENV="$HOME/venvs/colas"
if [[ ! -x "$VENV/bin/python" ]]; then
    python3 -m venv "$VENV"
    "$VENV/bin/pip" install -q -U pip
    "$VENV/bin/pip" install -q "vllm==0.17.0" "flashinfer-cubin==0.6.4" "openai>=1.40" "transformers>=4.56,<5" \
        bm25s numpy pandas matplotlib ipykernel
    "$VENV/bin/pip" install -q "flashinfer-jit-cache==0.6.4" --extra-index-url https://flashinfer.ai/whl/cu128
    "$VENV/bin/python" -m ipykernel install --user --name colas --display-name "COLAs (venv)"
fi
"$VENV/bin/python" -c "import torch, vllm, bm25s, openai; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu ok', torch.cuda.is_available(), 'vllm', vllm.__version__)"
