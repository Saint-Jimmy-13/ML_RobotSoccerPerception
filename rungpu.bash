#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_TAG="${1:-mlhw2_robotsoccer:latest}"

GPU_FLAG=()
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    GPU_FLAG=(--gpus all)
else
    echo "No NVIDIA GPU detected; starting container in CPU mode."
fi

docker run \
    --rm \
    -it \
    --name mlhw2_robotsoccer \
    "${GPU_FLAG[@]}" \
    -p 127.0.0.1:8888:8888 \
    --ipc=host \
    --user "$(id -u):$(id -g)" \
    -v "${SCRIPT_DIR}:/workspace" \
    "${IMAGE_TAG}"
