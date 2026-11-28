#!/bin/bash
set -euo pipefail
# Usage: ./build.bash [Dockerfile] [version] [base_image]

IMAGENAME=mlhw2_robotsoccer
DOCKERFILE=${1:-Dockerfile}
VERSION=${2:-latest}
BASE_IMAGE=${3:-tensorflow/tensorflow:2.13.0-gpu-jupyter}

echo "Building image: ${IMAGENAME}:${VERSION} using ${DOCKERFILE} (BASE_IMAGE=${BASE_IMAGE})"
echo "UID=$(id -u), GID=$(id -g)"

docker build \
    --build-arg UID="$(id -u)" \
    --build-arg GID="$(id -g)" \
    --build-arg BASE_IMAGE="${BASE_IMAGE}" \
    -t "${IMAGENAME}:${VERSION}" \
    -f "${DOCKERFILE}" .
