from __future__ import annotations

import json
from pathlib import Path
import subprocess


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_use_case_owns_model_contract_but_not_backend_runtime() -> None:
    model = PROJECT_ROOT / "model_repository" / "sglang_mis"
    config = (model / "config.pbtxt").read_text()
    assert 'backend: "sglang"' in config
    assert 'key: "SGLANG_ADAPTER"' in config
    assert (model / "1" / "adapter.py").is_file()
    assert (model / "1" / "model.json").is_file()
    assert not (PROJECT_ROOT / "backend").exists()
    assert not (PROJECT_ROOT / "src").exists()
    assert not (model / "1" / "model.py").exists()
    assert not (model / "1" / "worker.py").exists()


def test_qwen3_mis_configuration_is_local_to_use_case() -> None:
    model = PROJECT_ROOT / "model_repository" / "sglang_mis"
    engine_config = json.loads((model / "1" / "model.json").read_text())
    adapter_source = (model / "1" / "adapter.py").read_text()
    assert engine_config["model_path"] == "Qwen/Qwen3-0.6B"
    assert engine_config["enable_mis"] is True
    assert engine_config["mem_fraction_static"] == 0.25
    assert engine_config["max_prefill_tokens"] == 8192
    assert engine_config["disable_overlap_schedule"] is True
    assert "ITEM_EMBEDS" in adapter_source
    assert "ITEM_EMBEDS_BF16_BITS" in adapter_source
    assert 'name: "ITEM_EMBEDS_BF16_BITS"' in (model / "config.pbtxt").read_text()
    assert "async_score" in adapter_source


def test_three_class_score_contract_is_consistent_across_deployments() -> None:
    model_json_paths = (
        PROJECT_ROOT / "model_repository" / "sglang_mis" / "1" / "model.json",
        PROJECT_ROOT / "deploy" / "common" / "sglang" / "model.json",
    )
    for path in model_json_paths:
        engine_config = json.loads(path.read_text())
        override = json.loads(engine_config["json_model_override_args"])
        assert override["num_labels"] == 3

    config_paths = (
        PROJECT_ROOT / "model_repository" / "sglang_mis" / "config.pbtxt",
        PROJECT_ROOT / "rpc_model_repository" / "sglang_mis_rpc" / "config.pbtxt",
        PROJECT_ROOT / "deploy" / "common" / "triton_model" / "config.pbtxt",
    )
    for path in config_paths:
        config = path.read_text()
        assert 'name: "SCORES"' in config
        assert "dims: [ -1, 3 ]" in config

    assert (
        "SCORE_CLASSES = 3"
        in (PROJECT_ROOT / "rpc_transport" / "protocol.py").read_text()
    )
    assert (
        "SCORE_CLASSES = 3"
        in (PROJECT_ROOT / "deploy" / "common" / "sglang" / "shim.py").read_text()
    )
    assert (
        "SCORE_CLASSES = 3"
        in (
            PROJECT_ROOT / "deploy" / "common" / "triton_model" / "1" / "model.py"
        ).read_text()
    )


def test_internal_transport_contract_is_explicit() -> None:
    model = PROJECT_ROOT / "model_repository" / "sglang_mis"
    config = (model / "config.pbtxt").read_text()
    assert 'key: "WORKER_SHARED_MEMORY_BYTES"' in config
    assert 'key: "WORKER_TRANSPORT"' in config
    assert 'string_value: "memfd"' in config
    assert 'key: "WORKER_GC_MODE"' in config
    assert 'string_value: "/opt/sglang-runtime/bin/python"' in config


def test_worker_transport_config_can_be_switched(tmp_path: Path) -> None:
    source = PROJECT_ROOT / "model_repository" / "sglang_mis" / "config.pbtxt"
    config = tmp_path / "config.pbtxt"
    config.write_text(source.read_text())

    subprocess.run(
        [
            "python3",
            str(PROJECT_ROOT / "ci" / "set_worker_transport.py"),
            str(config),
            "pickle",
        ],
        check=True,
    )

    updated = config.read_text()
    assert 'key: "WORKER_TRANSPORT"' in updated
    assert 'string_value: "pickle"' in updated

    for diagnostic in (
        "sglang_invalid",
        "sglang_invalid_config",
        "sglang_invalid_version",
    ):
        diagnostic_config = (
            PROJECT_ROOT
            / "diagnostics"
            / "model_repository"
            / diagnostic
            / "config.pbtxt"
        ).read_text()
        assert 'string_value: "/opt/sglang-runtime/bin/python"' in diagnostic_config


def test_gpu_ci_uses_worker_only_runtime() -> None:
    remote_runner = (PROJECT_ROOT / "ci" / "run_runpod_remote.sh").read_text()
    dockerfile = (PROJECT_ROOT / "deploy" / "Dockerfile").read_text()
    combined = remote_runner + dockerfile
    assert 'bash "${BACKEND_ROOT}/deploy/install.sh"' in remote_runner
    assert "TRITON_SERVER_VERSION=2.69.0" in remote_runner
    assert "/opt/sglang-runtime/verify_runtime.py --require-cuda" in remote_runner
    assert "--break-system-packages" not in combined
    assert "numpy-1.26.4.dist-info" not in combined
    assert "/usr/local/lib/python" not in combined


def test_repository_has_apache_license_and_notice() -> None:
    license_text = (PROJECT_ROOT / "LICENSE").read_text()
    notice_text = (PROJECT_ROOT / "NOTICE").read_text()

    assert "Apache License" in license_text
    assert "Version 2.0, January 2004" in license_text
    assert "Copyright 2026 The triton_sglang_mis Authors" in notice_text


def test_public_repository_metadata_and_guides_are_present() -> None:
    for path in (
        "CONTRIBUTING.md",
        "SECURITY.md",
        "docs/architecture.md",
        "docs/development.md",
        "docs/release-checklist.md",
        "docs/class-score-contract.md",
        "docs/benchmarks/README.md",
    ):
        assert (PROJECT_ROOT / path).is_file(), path


def test_gpu_benchmark_is_informational_and_covers_mis_concurrency() -> None:
    benchmark = (PROJECT_ROOT / "ci" / "run_mis_benchmark.sh").read_text()
    remote_runner = (PROJECT_ROOT / "ci" / "run_runpod_remote.sh").read_text()

    assert 'BENCHMARK_CONCURRENCIES:-"1 2 4 8"' in benchmark
    assert "--embedding-format bf16-bits" in benchmark
    assert "BENCHMARK_REQUESTS:-100" in benchmark
    assert "BENCHMARK_WARMUPS:-10" in benchmark
    assert 'bash "${MIS_ROOT}/ci/run_mis_benchmark.sh" || true' in remote_runner
    assert 'BENCHMARK_TRANSPORTS:-"memfd pickle"' in benchmark
    assert "set_worker_transport.py" in benchmark


def test_gpu_suites_fail_fast_per_suite_for_actionable_logs() -> None:
    runner = (PROJECT_ROOT / "ci" / "run_gpu_tests.sh").read_text()
    assert "--maxfail=1" in runner
    assert "break" in runner
    assert 'if [[ "${ret}" == 0 && "${RUN_FAULT_TESTS}" == 1 ]]' in runner


def test_runpod_placement_envelope_is_pinned() -> None:
    attempt_runner = (PROJECT_ROOT / "ci" / "run_runpod_attempt.sh").read_text()

    for expected in (
        'cloudType: "SECURE"',
        'allowedCudaVersions: ["13.0", "12.9", "12.8"]',
        "interruptible: false",
        'dataCenterIds: ["US-TX-4"]',
        'dataCenterPriority: "custom"',
        'gpuTypePriority: "custom"',
        "minVCPUPerGPU: 8",
        "minRAMPerGPU: 64",
        "minDiskBandwidthMBps: 1000",
        "minDownloadMbps: 1000",
        "minUploadMbps: 500",
    ):
        assert expected in attempt_runner


def test_runpod_has_explicit_capacity_recovery_profile() -> None:
    attempt_runner = (PROJECT_ROOT / "ci" / "run_runpod_attempt.sh").read_text()
    assert "PLACEMENT_PROFILE=${RUNPOD_PLACEMENT_PROFILE:-pinned}" in attempt_runner
    assert '"${PLACEMENT_PROFILE}" == "available"' in attempt_runner
    assert attempt_runner.count("minDownloadMbps: 1000") == 2


def test_benchmark_runners_capture_redacted_system_snapshot() -> None:
    collector = (PROJECT_ROOT / "ci" / "collect_system_snapshot.sh").read_text()
    for expected in (
        "ami-id",
        "placement/availability-zone",
        "lscpu --json",
        "cpu-governors.txt",
        "docker-info.txt",
        "nvidia-smi-q.txt",
        "pip list --format=freeze",
        "SHA256SUMS",
    ):
        assert expected in collector

    for forbidden in ("printenv", "instance-id", "public-ipv4", "local-ipv4"):
        assert forbidden not in collector

    for runner_name in (
        "run_aws_g6e_comparison.sh",
        "run_mis_benchmark.sh",
        "run_mixed_items_benchmark.sh",
        "run_rpc_benchmark.sh",
        "run_rpc_diagnostic.sh",
        "run_sglang_config_benchmark.sh",
    ):
        runner = (PROJECT_ROOT / "ci" / runner_name).read_text()
        assert "collect_system_snapshot.sh" in runner


def test_standalone_sglang_shim_keeps_latency_safety() -> None:
    shim = (PROJECT_ROOT / "deploy" / "common" / "sglang" / "shim.py").read_text()
    assert "from rpc_transport" not in shim
    assert "from sglang import Engine" in shim
    assert "MAX_ITEMS = 500" in shim
    assert "SCORE_CLASSES = 3" in shim
    assert "WIDTH = 1024" in shim
    assert 'protocol_version = "HTTP/1.1"' in shim
    assert "disable_nagle_algorithm = True" in shim
    assert "run_coroutine_threadsafe" in shim
    assert "future.cancel()" in shim
