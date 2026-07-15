#!/usr/bin/env bash
set -uo pipefail

ATTEMPT=${1:?usage: run_runpod_attempt.sh ATTEMPT}
PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ARTIFACT_DIR="${PROJECT_ROOT}/artifacts/attempt-${ATTEMPT}"
RUNPOD_API_URL=${RUNPOD_API_URL:-https://rest.runpod.io/v1}
SSH_KEY=${SSH_KEY:-/tmp/runpod-ci-key}
SOURCE_ARCHIVE="${RUNNER_TEMP:-/tmp}/sglang-ci-source.tar.gz"
PLACEMENT_PROFILE=${RUNPOD_PLACEMENT_PROFILE:-pinned}
POD_ID=
SSH_HOST=
SSH_PORT=

mkdir -p "${ARTIFACT_DIR}"

finish() {
  local status=$?
  printf '%s\n' "${status}" >"${ARTIFACT_DIR}/attempt-exit-status.txt"
  if [[ -n "${POD_ID}" ]]; then
    curl --silent --show-error \
      --request DELETE "${RUNPOD_API_URL}/pods/${POD_ID}" \
      --header "Authorization: Bearer ${RUNPOD_API_KEY}" \
      >"${ARTIFACT_DIR}/pod-delete-response.txt" 2>&1 || true
  fi
  exit "${status}"
}
trap finish EXIT

public_key=$(cat "${SSH_KEY}.pub")
startup='apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends openssh-server && mkdir -p /run/sshd /root/.ssh && chmod 700 /root/.ssh && printf "%s\n" "$SSH_PUBLIC_KEY" >/root/.ssh/authorized_keys && chmod 600 /root/.ssh/authorized_keys && exec timeout --signal=TERM 5100 /usr/sbin/sshd -D -e'
if [[ "${PLACEMENT_PROFILE}" == "pinned" ]]; then
  placement=$(jq -n '{dataCenterIds: ["US-TX-4"], dataCenterPriority: "custom", minVCPUPerGPU: 8, minRAMPerGPU: 64, minDiskBandwidthMBps: 1000, minDownloadMbps: 1000, minUploadMbps: 500}')
elif [[ "${PLACEMENT_PROFILE}" == "available" ]]; then
  placement=$(jq -n '{minVCPUPerGPU: 8, minRAMPerGPU: 64, minDiskBandwidthMBps: 1000, minDownloadMbps: 1000, minUploadMbps: 500}')
else
  echo "RUNPOD_PLACEMENT_PROFILE must be pinned or available" >&2
  exit 2
fi
jq -n \
  --arg name "sglang-ci-${GITHUB_RUN_ID:-local}-${GITHUB_RUN_ATTEMPT:-1}-${ATTEMPT}" \
  --arg public_key "${public_key}" \
  --arg startup "${startup}" \
  --argjson placement "${placement}" \
  '{
    name: $name,
    imageName: "nvcr.io/nvidia/tritonserver:26.05-py3",
    allowedCudaVersions: ["13.0", "12.9", "12.8"],
    gpuTypeIds: ["NVIDIA L40S"],
    gpuTypePriority: "custom",
    gpuCount: 1,
    cloudType: "SECURE",
    interruptible: false,
    containerDiskInGb: 100,
    volumeInGb: 0,
    ports: ["22/tcp"],
    env: {SSH_PUBLIC_KEY: $public_key},
    dockerStartCmd: ["bash", "-lc", $startup]
  } + $placement' >"${ARTIFACT_DIR}/pod-create-request.json"

if ! curl --fail-with-body --silent --show-error \
  --request POST "${RUNPOD_API_URL}/pods" \
  --header "Authorization: Bearer ${RUNPOD_API_KEY}" \
  --header 'Content-Type: application/json' \
  --data @"${ARTIFACT_DIR}/pod-create-request.json" \
  >"${ARTIFACT_DIR}/pod-create-response.json"; then
  exit 75
fi
POD_ID=$(jq -er '.id' "${ARTIFACT_DIR}/pod-create-response.json") || exit 75
printf '%s\n' "${POD_ID}" >"${ARTIFACT_DIR}/pod-id.txt"

for _ in $(seq 1 180); do
  if pod=$(curl --fail --silent --show-error \
    "${RUNPOD_API_URL}/pods/${POD_ID}" \
    --header "Authorization: Bearer ${RUNPOD_API_KEY}"); then
    printf '%s\n' "${pod}" >"${ARTIFACT_DIR}/pod-last-status.json"
    SSH_HOST=$(jq -r '.publicIp // empty' <<<"${pod}")
    SSH_PORT=$(jq -r '.portMappings["22"] // empty' <<<"${pod}")
  fi
  if [[ -n "${SSH_HOST}" && -n "${SSH_PORT}" ]] && \
    ssh -i "${SSH_KEY}" -p "${SSH_PORT}" \
      -o BatchMode=yes -o StrictHostKeyChecking=no \
      -o ConnectTimeout=5 root@"${SSH_HOST}" true; then
    break
  fi
  sleep 5
done
if [[ -z "${SSH_HOST}" || -z "${SSH_PORT}" ]] || ! \
  ssh -i "${SSH_KEY}" -p "${SSH_PORT}" \
    -o BatchMode=yes -o StrictHostKeyChecking=no \
    -o ConnectTimeout=5 root@"${SSH_HOST}" true; then
  exit 75
fi

if ! scp -i "${SSH_KEY}" -P "${SSH_PORT}" \
  -o StrictHostKeyChecking=no -o ConnectTimeout=15 \
  "${SOURCE_ARCHIVE}" root@"${SSH_HOST}":/tmp/; then
  exit 75
fi
if ! ssh -i "${SSH_KEY}" -p "${SSH_PORT}" \
  -o StrictHostKeyChecking=no -o ConnectTimeout=15 \
  root@"${SSH_HOST}" \
  'mkdir -p /workspace/sglang-ci && tar -xzf /tmp/sglang-ci-source.tar.gz -C /workspace/sglang-ci'; then
  exit 75
fi

ssh -i "${SSH_KEY}" -p "${SSH_PORT}" \
  -o StrictHostKeyChecking=no -o ConnectTimeout=15 \
  -o ServerAliveInterval=15 -o ServerAliveCountMax=20 \
  root@"${SSH_HOST}" \
  "SOAK_SECONDS='${SOAK_SECONDS:-0}' LIFECYCLE_SOAK_CYCLES='${LIFECYCLE_SOAK_CYCLES:-0}' bash /workspace/sglang-ci/triton_sglang_mis/ci/run_runpod_remote.sh"
remote_status=$?

artifacts_copied=0
for _ in 1 2 3; do
  if scp -i "${SSH_KEY}" -P "${SSH_PORT}" -r \
    -o StrictHostKeyChecking=no -o ConnectTimeout=15 \
    root@"${SSH_HOST}":/workspace/sglang-ci/triton_sglang_mis/artifacts/. \
    "${ARTIFACT_DIR}/"; then
    artifacts_copied=1
    break
  fi
  sleep 5
done

if [[ "${artifacts_copied}" != 1 ]]; then
  exit 75
fi

if [[ "${remote_status}" == 0 ]]; then
  exit 0
fi
if [[ "${remote_status}" == 255 || "${remote_status}" == 75 ]]; then
  exit 75
fi
if grep -Eiq \
  'No accelerator .* available|worker exited before startup handshake' \
  "${ARTIFACT_DIR}"/triton*.log 2>/dev/null; then
  exit 75
fi
exit "${remote_status}"
