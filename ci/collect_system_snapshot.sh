#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
WORKSPACE_ROOT=${WORKSPACE_ROOT:-$(dirname -- "${PROJECT_ROOT}")}
BACKEND_ROOT=${BACKEND_ROOT:-${WORKSPACE_ROOT}/sglang_backend}
OUTPUT_DIR=${1:-${PROJECT_ROOT}/artifacts/system-snapshot}
PYTHON_BIN=${PYTHON_BIN:-python3}
IMDS_BASE=http://169.254.169.254/latest

umask 077
mkdir -p "${OUTPUT_DIR}"

capture() {
  local name=$1
  shift
  if command -v "$1" >/dev/null 2>&1; then
    "$@" >"${OUTPUT_DIR}/${name}" 2>&1 || true
  else
    printf 'unavailable: %s\n' "$1" >"${OUTPUT_DIR}/${name}"
  fi
}

collect_imds() {
  local token
  token=$(curl --fail --silent --show-error \
    --connect-timeout 1 --max-time 2 \
    --request PUT \
    --header 'X-aws-ec2-metadata-token-ttl-seconds: 60' \
    "${IMDS_BASE}/api/token" 2>/dev/null || true)
  if [[ -z "${token}" ]]; then
    printf '%s\n' 'unavailable: EC2 IMDSv2'
    return
  fi

  local key path value
  while read -r key path; do
    value=$(curl --fail --silent --show-error \
      --connect-timeout 1 --max-time 2 \
      --header "X-aws-ec2-metadata-token: ${token}" \
      "${IMDS_BASE}/meta-data/${path}" 2>/dev/null || true)
    printf '%s=%s\n' "${key}" "${value:-unavailable}"
  done <<'EOF'
ami_id ami-id
instance_type instance-type
availability_zone placement/availability-zone
region placement/region
instance_lifecycle instance-life-cycle
EOF
}

collect_cpu_governors() {
  local file found=0
  for file in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    if [[ -r "${file}" ]]; then
      found=1
      printf '%s=%s\n' "${file}" "$(<"${file}")"
    fi
  done
  if [[ "${found}" == 0 ]]; then
    printf '%s\n' 'unavailable: cpufreq governor is not exposed by this host'
  fi
}

collect_network_links() {
  if ! command -v ip >/dev/null 2>&1; then
    printf '%s\n' 'unavailable: ip'
    return
  fi
  ip -o link show | sed -E \
    's/link\/(ether|loopback) [^ ]+/link\/\1 REDACTED/g'
}

collect_docker_network_options() {
  if ! command -v docker >/dev/null 2>&1; then
    printf '%s\n' 'unavailable: docker'
    return
  fi
  local network_id
  while read -r network_id; do
    docker network inspect --format \
      '{{.Name}} driver={{.Driver}} internal={{.Internal}} options={{json .Options}}' \
      "${network_id}" 2>/dev/null || true
  done < <(docker network ls --quiet 2>/dev/null)
}

collect_docker_info() {
  if ! command -v docker >/dev/null 2>&1; then
    printf '%s\n' 'unavailable: docker'
    return
  fi
  docker info --format \
    'server_version={{.ServerVersion}}
storage_driver={{.Driver}}
logging_driver={{.LoggingDriver}}
cgroup_driver={{.CgroupDriver}}
cgroup_version={{.CgroupVersion}}
kernel_version={{.KernelVersion}}
operating_system={{.OperatingSystem}}
os_type={{.OSType}}
architecture={{.Architecture}}
cpus={{.NCPU}}
memory_bytes={{.MemTotal}}
docker_root_dir={{.DockerRootDir}}
experimental={{.ExperimentalBuild}}
security_options={{json .SecurityOptions}}' 2>&1 || true
}

collect_git_state() {
  local name path
  for name in triton_sglang_mis sglang_backend; do
    path=${PROJECT_ROOT}
    if [[ "${name}" == "sglang_backend" ]]; then
      path=${BACKEND_ROOT}
    fi
    if git -C "${path}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
      printf '%s_commit=%s\n' "${name}" "$(git -C "${path}" rev-parse HEAD)"
      printf '%s_branch=%s\n' "${name}" \
        "$(git -C "${path}" branch --show-current || true)"
      if [[ -n $(git -C "${path}" status --porcelain) ]]; then
        printf '%s_worktree=dirty\n' "${name}"
      else
        printf '%s_worktree=clean\n' "${name}"
      fi
    else
      printf '%s=unavailable\n' "${name}"
    fi
  done
}

collect_versions() {
  printf 'captured_at_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'hostname_redacted=true\n'
  printf 'kernel_name=%s\n' "$(uname -s)"
  printf 'kernel_release=%s\n' "$(uname -r)"
  printf 'kernel_version=%s\n' "$(uname -v)"
  printf 'machine=%s\n' "$(uname -m)"
  if command -v docker >/dev/null 2>&1; then
    docker --version
    docker compose version 2>/dev/null || true
  fi
  if command -v nvidia-ctk >/dev/null 2>&1; then
    nvidia-ctk --version
  fi
  if command -v nvidia-container-cli >/dev/null 2>&1; then
    nvidia-container-cli --version
  fi
  "${PYTHON_BIN}" --version 2>&1 || true
}

collect_imds >"${OUTPUT_DIR}/ec2-metadata.txt"
collect_cpu_governors >"${OUTPUT_DIR}/cpu-governors.txt"
collect_network_links >"${OUTPUT_DIR}/network-links-redacted.txt"
collect_docker_network_options >"${OUTPUT_DIR}/docker-network-options.txt"
collect_docker_info >"${OUTPUT_DIR}/docker-info.txt"
collect_git_state >"${OUTPUT_DIR}/git-state.txt"
collect_versions >"${OUTPUT_DIR}/versions.txt"

capture os-release.txt cat /etc/os-release
capture kernel-command-line.txt cat /proc/cmdline
capture lscpu.json lscpu --json
capture memory.txt free --bytes
capture swap.txt swapon --show --bytes
capture lsblk.json lsblk --json --output-all
capture filesystems.txt df --human-readable --print-type
capture mounts.json findmnt --json
capture timedatectl.txt timedatectl
capture sysctl-performance.txt sysctl \
  kernel.numa_balancing kernel.sched_autogroup_enabled \
  net.core.rmem_max net.core.wmem_max \
  net.ipv4.tcp_congestion_control net.ipv4.tcp_mtu_probing \
  vm.swappiness vm.zone_reclaim_mode
capture ulimit.txt bash -c 'ulimit -a'
capture numactl.txt numactl --hardware
capture nvme-list.json nvme list --output-format=json

capture docker-version.json docker version --format '{{json .}}'
capture docker-images.txt docker image ls --digests --no-trunc
capture docker-containers.txt docker ps --no-trunc --format \
  '{{.Names}} image={{.Image}} status={{.Status}} networks={{.Networks}}'

capture nvidia-smi-q.txt nvidia-smi -q
capture nvidia-supported-clocks.txt nvidia-smi -q -d SUPPORTED_CLOCKS
capture nvidia-topology.txt nvidia-smi topo --matrix
capture nvidia-gpu.csv nvidia-smi \
  --query-gpu=timestamp,name,uuid,driver_version,pstate,persistence_mode,power.limit,clocks.sm,clocks.mem,memory.total,memory.used,temperature.gpu \
  --format=csv
capture nvidia-processes.csv nvidia-smi \
  --query-compute-apps=pid,process_name,used_memory \
  --format=csv

capture python-packages.txt "${PYTHON_BIN}" -m pip list --format=freeze
capture dpkg-packages.txt dpkg-query --show \
  --showformat='${binary:Package}\t${Version}\n'

hash_command=()
if command -v sha256sum >/dev/null 2>&1; then
  hash_command=(sha256sum)
elif command -v shasum >/dev/null 2>&1; then
  hash_command=(shasum -a 256)
fi
if ((${#hash_command[@]})); then
  (
    cd "${OUTPUT_DIR}"
    while IFS= read -r -d '' file; do
      "${hash_command[@]}" "${file}"
    done < <(find . -type f ! -name SHA256SUMS -print0)
  ) | LC_ALL=C sort -k2 >"${OUTPUT_DIR}/SHA256SUMS"
fi

printf 'System snapshot written to %s\n' "${OUTPUT_DIR}"
