#!/usr/bin/env bash
# Start a vLLM OpenAI-compatible server on this job's GPU.
# The model is Qwen3.5-4B by default. Set MODEL to serve another Qwen3.5 model with the same settings:
#   MODEL=Qwen/Qwen3.5-27B bash serve_qwen.sh
# Extra arguments are passed to vllm serve as they are.
set -euo pipefail

source "$HOME/venvs/colas/bin/activate"
export HF_HOME=/staging/a/aaneja4/hf_cache

# HTCondor sets CUDA_VISIBLE_DEVICES to a GPU UUID; vLLM needs an index.
# When NVML sees only our GPU (newer CHTC jobs), it is index 0. Otherwise find its place in PCI order.
NVML_COUNT=$(python -c "from vllm.third_party import pynvml as n; n.nvmlInit(); print(n.nvmlDeviceGetCount())")
if [[ "${CUDA_VISIBLE_DEVICES:-}" == GPU-* ]] && [[ "$NVML_COUNT" == 1 ]]; then
    export CUDA_VISIBLE_DEVICES=0
elif [[ "${CUDA_VISIBLE_DEVICES:-}" == GPU-* ]]; then
    BUS=$(python -c "import torch; print('%02x' % torch.cuda.get_device_properties(0).pci_bus_id)")
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES=$(ls /proc/driver/nvidia/gpus | sort | grep -n ":$BUS:" | cut -d: -f1 | awk '{print $1-1}')
fi
echo "using GPU index $CUDA_VISIBLE_DEVICES"

# exec vllm serve Qwen/Qwen2.5-7B-Instruct \
#     --enable-auto-tool-choice --tool-call-parser hermes \
#     --port "${PORT:-8000}" --max-model-len 32768 "$@"

MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
echo "serving $MODEL"

# No --enforce-eager: CUDA graphs are on. On vLLM 0.17 they are stable under load and make generation ~2.5x faster
# (tested 2026-11-27: 200 tasks in 12 min with 96 client threads, vs 40 min eager with 16).
exec vllm serve "$MODEL" \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3 \
    --generation-config vllm \
    --port "${PORT:-8000}" --max-model-len 65536 "$@"
