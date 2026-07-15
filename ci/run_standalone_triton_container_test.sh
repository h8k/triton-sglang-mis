#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRITON_IMAGE="${TRITON_IMAGE:-nvcr.io/nvidia/tritonserver:26.05-py3@sha256:f319b4364ab48ab44c846654c4aca8ed1e1c6c1687a7c510d1c58b524ca84cdc}"
CONTAINER_NAME="standalone-triton-integration-${GITHUB_RUN_ID:-local}-$$"
FAKE_LOG="$(mktemp)"
TRITON_LOG="$(mktemp)"
RESULT_JSON="$(mktemp)"
FAKE_PID=""

cleanup() {
  status=$?
  docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
  if [[ -n "${FAKE_PID}" ]]; then
    kill "${FAKE_PID}" >/dev/null 2>&1 || true
    wait "${FAKE_PID}" >/dev/null 2>&1 || true
  fi
  if [[ ${status} -ne 0 ]]; then
    printf '%s\n' "----- fake SGLang log -----"
    cat "${FAKE_LOG}"
    printf '%s\n' "----- Triton log -----"
    cat "${TRITON_LOG}"
  fi
  rm -f "${FAKE_LOG}" "${TRITON_LOG}" "${RESULT_JSON}"
  exit "${status}"
}
trap cleanup EXIT

scenario() {
  printf '\n[%s] %s\n' "$1" "$2"
}

wait_fake_ready() {
  for _ in $(seq 1 30); do
    if curl --fail --silent http://127.0.0.1:19000/health >/dev/null; then
      return
    fi
    sleep 1
  done
  echo "fake SGLang did not become ready" >&2
  return 1
}

start_fake() {
  PYTHONPATH="${ROOT}" python tests/integration/fake_sglang_server.py \
    >>"${FAKE_LOG}" 2>&1 &
  FAKE_PID=$!
  wait_fake_ready
}

stop_fake() {
  if [[ -n "${FAKE_PID}" ]]; then
    kill "${FAKE_PID}"
    wait "${FAKE_PID}" >/dev/null 2>&1 || true
    FAKE_PID=""
  fi
}

wait_triton_ready() {
  for _ in $(seq 1 180); do
    if curl --fail --silent \
      http://127.0.0.1:8000/v2/models/sglang_mis_rpc/ready >/dev/null; then
      return
    fi
    if ! docker inspect "${CONTAINER_NAME}" >/dev/null 2>&1; then
      echo "Triton exited before the model became ready" >&2
      return 1
    fi
    sleep 1
  done
  echo "Triton model did not become ready" >&2
  return 1
}

assert_triton_ready() {
  curl --fail --silent \
    http://127.0.0.1:8000/v2/models/sglang_mis_rpc/ready >/dev/null
}

wait_triton_not_ready() {
  for _ in $(seq 1 30); do
    if ! curl --fail --silent \
      http://127.0.0.1:8000/v2/models/sglang_mis_rpc/ready >/dev/null 2>&1; then
      return
    fi
    sleep 1
  done
  echo "Triton model stayed ready after unload" >&2
  return 1
}

set_faults() {
  curl --fail --silent \
    --request PUT \
    --header "Content-Type: application/json" \
    --data "$1" \
    http://127.0.0.1:19000/control/faults >/dev/null
}

assert_faults_drained() {
  curl --fail --silent http://127.0.0.1:19000/control/faults |
    python -c 'import json,sys; value=json.load(sys.stdin); assert value["remaining"] == 0, value'
}

expect_success() {
  python tests/integration/triton_infer_probe.py --items "${1:-3}"
}

expect_error() {
  python tests/integration/triton_infer_probe.py --expect-error "$1"
}

cd "${ROOT}"
scenario S00 "start fake SGLang and the real CPU-only Triton container"
start_fake
docker pull "${TRITON_IMAGE}"
docker run --detach --rm \
  --name "${CONTAINER_NAME}" \
  --network host \
  --shm-size 1g \
  --env SGLANG_RPC_TIMEOUT=0.5 \
  --volume "${ROOT}/deploy/common/triton_model:/models/sglang_mis_rpc:ro" \
  "${TRITON_IMAGE}" \
  /opt/tritonserver/bin/tritonserver \
  --model-repository=/models \
  --model-control-mode=explicit \
  --load-model=sglang_mis_rpc \
  --strict-readiness=true \
  --allow-gpu-metrics=false \
  --log-verbose=1 >/dev/null

docker logs --follow "${CONTAINER_NAME}" >"${TRITON_LOG}" 2>&1 &
wait_triton_ready

scenario S01 "healthy BF16 traffic succeeds at concurrency eight"
python client.py \
  --url 127.0.0.1:8000 \
  --model sglang_mis_rpc \
  --items 3 \
  --requests 16 \
  --warmups 8 \
  --concurrency 8 \
  --embedding-format bf16-bits >"${RESULT_JSON}"
python - "${RESULT_JSON}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as result_file:
    result = json.load(result_file)

assert result["items"] == 3
assert result["requests"] == 16
assert result["concurrency"] == 8
assert result["first_result"]["scores_shape"] == [3, 3]
assert result["first_result"]["score_sum"] == 3.0
assert result["first_result"]["prompt_tokens"] == 10
print(json.dumps(result, indent=2))
PY

scenario S02 "the maximum supported 500-document request succeeds"
expect_success 500

scenario S03 "removed FP32 input and 501 documents are rejected"
if python client.py --url 127.0.0.1:8000 --model sglang_mis_rpc \
  --items 1 --requests 1 --warmups 0 --embedding-format fp32 \
  >/dev/null 2>&1; then
  echo "Triton unexpectedly accepted the removed FP32 input" >&2
  exit 1
fi
if python client.py --url 127.0.0.1:8000 --model sglang_mis_rpc \
  --items 501 --requests 1 --warmups 0 --embedding-format bf16-bits \
  >/dev/null 2>&1; then
  echo "Triton unexpectedly accepted 501 documents" >&2
  exit 1
fi
assert_triton_ready

scenario S04 "one connection reset is hidden by the bounded retry"
set_faults '{"faults":[{"kind":"close"}]}'
expect_success
assert_faults_drained

scenario S05 "two connection resets exhaust the retry, then recover"
set_faults '{"faults":[{"kind":"close"},{"kind":"close"}]}'
expect_error "Remote end closed connection"
assert_faults_drained
assert_triton_ready
expect_success

scenario S06 "downstream HTTP 503 becomes a request error, then recovers"
set_faults '{"faults":[{"kind":"http_503"}]}'
expect_error "SGLang RPC 503"
assert_faults_drained
assert_triton_ready
expect_success

scenario S07 "truncated score body is rejected, then recovers"
set_faults '{"faults":[{"kind":"malformed_body"}]}'
expect_error "invalid SGLang response shape"
assert_faults_drained
assert_triton_ready
expect_success

scenario S08 "wrong item count is rejected, then recovers"
set_faults '{"faults":[{"kind":"wrong_items"}]}'
expect_error "invalid SGLang response shape"
assert_faults_drained
assert_triton_ready
expect_success

scenario S09 "invalid prompt-token metadata is rejected, then recovers"
set_faults '{"faults":[{"kind":"invalid_prompt_tokens"}]}'
expect_error "not-an-integer"
assert_faults_drained
assert_triton_ready
expect_success

scenario S10 "two downstream timeouts exhaust the retry, then recover"
set_faults \
  '{"faults":[{"kind":"delay","seconds":1.25},{"kind":"delay","seconds":1.25}]}'
expect_error "timed out"
assert_faults_drained
assert_triton_ready
expect_success

scenario S11 "an idle downstream process replacement leaves inference recoverable"
stop_fake
start_fake
expect_success
assert_triton_ready

scenario S12 "a downstream outage fails requests but not Triton readiness"
stop_fake
expect_error "Connection refused"
assert_triton_ready
start_fake
expect_success

scenario S13 "Triton model unload and reload recreate the proxy cleanly"
curl --fail --silent --request POST \
  http://127.0.0.1:8000/v2/repository/models/sglang_mis_rpc/unload >/dev/null
wait_triton_not_ready
curl --fail --silent --request POST \
  http://127.0.0.1:8000/v2/repository/models/sglang_mis_rpc/load >/dev/null
wait_triton_ready
expect_success

scenario S14 "all eight Triton instances still serve traffic after recovery"
python client.py \
  --url 127.0.0.1:8000 \
  --model sglang_mis_rpc \
  --items 3 \
  --requests 32 \
  --warmups 8 \
  --concurrency 8 \
  --embedding-format bf16-bits >/dev/null

echo "standalone Triton CPU fault-injection integration suite passed"
