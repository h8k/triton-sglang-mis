# Reproduce the memfd and binary RPC benchmarks on one AWS g6e.2xlarge

This runbook starts from one empty GPU VM and finishes with both item-count
sweeps, the direct-RPC diagnostic, raw artifacts, and the production-shaped
two-container Compose deployment restored.

## 1. Provision the host

Use one EC2 `g6e.2xlarge` with:

- Ubuntu 24.04;
- one NVIDIA L40S with a working host driver;
- Docker, Docker Compose, and NVIDIA Container Toolkit;
- at least 200 GiB of root storage; and
- an SSH security-group rule restricted to the operator's source IP.

No inference port needs to be open in the security group. Compose publishes all
diagnostic ports on `127.0.0.1` only. The model is public; `HF_TOKEN` is optional
and only increases Hugging Face download limits.

Validate the host before cloning anything:

```bash
nvidia-smi
docker --version
docker compose version
docker run --rm --gpus all ubuntu:24.04 \
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
```

The recorded host used Ubuntu 24.04.4, driver 595.71.05, Docker 29.6.1,
Compose 5.3.1, and NVIDIA Container Toolkit 1.19.1. Newer compatible releases
are acceptable; record them with the artifacts rather than assuming they are
performance-equivalent.

The 2026-07-12 measurement host was on-demand AMI
`ami-0e07e3a6aa5cf5883` in `us-east-1a`, with kernel
`6.17.0-1019-aws`, eight AMD EPYC 7R13 vCPUs in one NUMA node, 61.9 GiB RAM,
and no swap. Its L40S exposed 46,068 MiB, persistence mode enabled, and a 350 W
power limit. Docker used overlayfs, cgroup v2, and a 1500-byte bridge MTU. The
root filesystem was ext4 on a 200 GiB EBS NVMe device; the 419 GiB instance
NVMe was mounted at `/opt/dlami/nvme`. CPU frequency governors were not exposed
to the guest. NUMA balancing was disabled; scheduler autogrouping was enabled.

### Capture the performance environment

Every benchmark runner in this runbook calls `ci/collect_system_snapshot.sh`
before measurement. You can also run it independently:

```bash
cd ~/sglang/triton_sglang_mis
PYTHON_BIN="$HOME/sglang/bench-venv/bin/python" \
bash ci/collect_system_snapshot.sh "$PWD/artifacts/system-snapshot"
```

The snapshot records the settings needed to explain or reproduce a performance
result:

- EC2 AMI, instance type, lifecycle, Region, and Availability Zone from IMDSv2;
- OS, kernel and boot command line, CPU topology, NUMA layout, CPU governors,
  RAM, swap, mounts, block devices, and NVMe inventory;
- selected scheduler, virtual-memory, and TCP sysctls plus process limits;
- Docker/Compose/runtime versions, storage and cgroup drivers, container image
  digests, running image names, network drivers, and MTU options;
- NVIDIA driver, GPU model and UUID, persistence/P-state, clocks, supported
  clocks, power limit, temperature, memory use, topology, and active processes;
- benchmark Python package versions; and
- exact commits, branches, and clean/dirty state for both sibling repositories.

The collector never queries IAM credentials and does not dump environment
variables or Git remote URLs. It also excludes the EC2 instance/account IDs,
host name, assigned IP addresses, MAC addresses, and Docker network subnets.
Treat the result as internal diagnostic data and review it before sharing: GPU
UUIDs and EBS/NVMe volume identifiers remain useful machine identifiers.

EC2 metadata and Linux block-device data do not expose configured gp3 IOPS or
throughput. Record the EBS volume type, size, provisioned IOPS, and provisioned
throughput from the EC2 launch configuration alongside the artifact. Reading
those values automatically would require AWS API credentials/IAM permissions,
which this credential-free collector deliberately does not require.

## 2. Check out the sibling repositories

The combined memfd image build consumes both repositories from one Docker build
context, so the directory names and sibling layout are required:

```text
~/sglang/
  sglang_backend/
  triton_sglang_mis/
```

```bash
mkdir -p ~/sglang
cd ~/sglang
git clone git@github.com:h8k/sglang_backend.git
git clone git@github.com:h8k/triton-sglang-mis.git triton_sglang_mis
```

For a historical result, check out the exact commits recorded in that result's
`environment.txt`. Otherwise use the intended branches from both repositories.

## 3. Install the benchmark client

The servers run in containers. The host only needs the Triton client, NumPy,
pytest, curl, and jq:

```bash
sudo apt-get update
sudo apt-get install --yes python3.12-venv jq curl
cd ~/sglang/triton_sglang_mis
python3 -m venv ~/sglang/bench-venv
~/sglang/bench-venv/bin/pip install --upgrade pip
~/sglang/bench-venv/bin/pip install -r tests/requirements.txt
~/sglang/bench-venv/bin/python -m pytest -q tests/unit
```

The recorded benchmark client used `tritonclient==2.69.0`. Input arrays for all
measured requests are created before the timed interval.

The checked-in `model.json` contains the selected L40S MIS tuning: a 0.25 static
memory fraction and the overlap scheduler disabled. The tuning rationale and
comparison with the original defaults are recorded in
`benchmarks/aws-g6e-sglang-tuning-2026-07-12.md`.

## 4. Run the full memfd versus binary RPC comparison

The script performs the complete state transition:

1. start the official Triton and SGLang images with Compose;
2. prime the cold model;
3. build the combined memfd image from the sibling backend checkout;
4. run 10, 50, 100, 200, 300, and 500 items at concurrency 1, 2, 4, and 8;
5. stop Compose and run the same matrix through memfd;
6. capture the system snapshot, GPU metadata, logs, per-case JSON, and
   comparison CSV; and
7. remove the memfd container and restore the binary RPC Compose deployment.

```bash
cd ~/sglang/triton_sglang_mis
PATH="$HOME/sglang/bench-venv/bin:$PATH" \
PYTHON_BIN="$HOME/sglang/bench-venv/bin/python" \
RESULT_DIR="$PWD/artifacts/aws-g6e-comparison" \
bash ci/run_aws_g6e_comparison.sh
```

The first combined-image build is large and can take several minutes. To reuse
an existing local image on a repeated run, set `BUILD_MEMFD_IMAGE=0` and use the
same `MEMFD_IMAGE` value.

Useful overrides are:

```bash
BENCHMARK_ITEMS="10 50 100 200 300 500"
BENCHMARK_CONCURRENCIES="1 2 4 8"
BENCHMARK_REQUESTS=100
BENCHMARK_WARMUPS=10
```

The script has an exit trap that removes the temporary memfd container and
brings Compose back up even if a benchmark case fails. Confirm readiness after
the run:

```bash
curl --fail http://localhost:18000/v2/models/sglang_mis_rpc/ready
docker compose -f compose.rpc.yml ps
```

## 5. Run the direct RPC versus Triton diagnostic

The SGLang diagnostic endpoint is loopback-only on port 19000. This command
compares it with the Triton path at concurrency eight and emits per-stage
timings:

```bash
cd ~/sglang/triton_sglang_mis
PATH="$HOME/sglang/bench-venv/bin:$PATH" \
PYTHONPATH="$PWD" \
PYTHON_BIN="$HOME/sglang/bench-venv/bin/python" \
RESULT_DIR="$PWD/artifacts/aws-rpc-diagnostic-c8" \
BENCHMARK_CONCURRENCY=8 \
bash ci/run_rpc_diagnostic.sh
```

The timing output separates request write, response-header wait, response-body
read, server binary decode, SGLang engine time, response encode, total RPC, and
Triton proxy time. See
`benchmarks/aws-g6e-rpc-c8-diagnostic-2026-07-12.md` for the TCP delayed-ACK
issue found with this instrumentation.

## 6. Interpret and preserve the result

The main output is `comparison.csv`; the JSON files retain full Mean, p50, p95,
p99, wall throughput, and timing detail. Preserve the entire result directory,
including:

- the complete `system-snapshot/` directory and its `SHA256SUMS` manifest;
- `environment.txt` and `nvidia-smi-q.txt` quick summaries;
- both repositories' commit IDs;
- server and container logs;
- cold-prime measurements;
- one-second GPU samples; and
- all per-case stderr files, including empty ones.

These are single-host informational measurements. Do not turn one 100-request
p99 observation into a production SLO. Use repeated, interleaved trials for a
release decision.

The EC2 instance continues billing after the script exits. Stop or terminate it
when the preserved service is no longer needed.
