#!/usr/bin/env bash
set -euo pipefail

MODEL_REPOSITORY=${MODEL_REPOSITORY:-/models}
MODEL_NAME=${MODEL_NAME:-sglang_mis}
HTTP_PORT=${HTTP_PORT:-8000}
GRPC_PORT=${GRPC_PORT:-8001}
METRICS_PORT=${METRICS_PORT:-8002}

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}

exec /opt/tritonserver/bin/tritonserver \
  --model-repository="${MODEL_REPOSITORY}" \
  --model-control-mode=explicit \
  --load-model="${MODEL_NAME}" \
  --http-port="${HTTP_PORT}" \
  --grpc-port="${GRPC_PORT}" \
  --metrics-port="${METRICS_PORT}" \
  --strict-readiness=true \
  --exit-timeout-secs=30
