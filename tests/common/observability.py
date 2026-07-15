from __future__ import annotations

import subprocess
import time
import urllib.request
from pathlib import Path


def metric_value(metrics_url: str, metric_name: str) -> float | None:
    with urllib.request.urlopen(metrics_url, timeout=5) as response:
        body = response.read().decode("utf-8")
    for line in body.splitlines():
        if line.startswith("#"):
            continue
        if line.startswith(metric_name + "{") or line.startswith(metric_name + " "):
            return float(line.rsplit(" ", maxsplit=1)[1])
    return None


def wait_metric_at_least(
    metrics_url: str,
    metric_name: str,
    minimum: float,
    timeout: float,
) -> float:
    deadline = time.monotonic() + timeout
    maximum = 0.0
    while time.monotonic() < deadline:
        value = metric_value(metrics_url, metric_name)
        if value is not None:
            maximum = max(maximum, value)
            if value >= minimum:
                return value
        time.sleep(0.005)
    raise TimeoutError(
        f"Did not observe {metric_name} >= {minimum}; maximum was {maximum}"
    )


def wait_metric_absent(metrics_url: str, metric_name: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if metric_value(metrics_url, metric_name) is None:
            return
        time.sleep(0.1)
    raise TimeoutError(f"Metric {metric_name} remained registered")


def segfault_count(path: Path | None) -> int | None:
    if path is None:
        return None
    if not path.exists():
        return 0
    return path.read_text(errors="replace").lower().count("segfault")


def log_contains(path: Path | None, text: str) -> bool:
    if path is None or not path.exists():
        return False
    return text in path.read_text(errors="replace")


def scheduler_pid() -> int:
    result = subprocess.run(
        ["pgrep", "-f", "^sglang::scheduler$"],
        check=True,
        capture_output=True,
        text=True,
    )
    pids = [int(line) for line in result.stdout.splitlines() if line.strip()]
    if len(pids) != 1:
        raise AssertionError(f"Expected one SGLang scheduler, found {pids}")
    return pids[0]


def gpu_processes() -> list[dict[str, int]]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    processes = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        pid, memory = (part.strip() for part in line.split(",", maxsplit=1))
        processes.append({"pid": int(pid), "memory_mib": int(memory)})
    return processes


def assert_gpu_workers_reaped(triton_pid: int | None) -> list[dict[str, int]]:
    processes = gpu_processes()
    if triton_pid is None:
        return processes
    # nvidia-smi reports host PIDs while tests run in the container PID
    # namespace on RunPod. A stock Triton CUDA context remains after unload
    # and measured 490 MiB on the validated L40S image. Accept that single
    # bounded context; SGLang engine workers consume materially more memory.
    if len(processes) <= 1 and all(
        process["memory_mib"] <= 1024 for process in processes
    ):
        return processes
    unexpected = [process for process in processes if process["pid"] != triton_pid]
    if unexpected:
        raise AssertionError(f"GPU worker processes survived unload: {unexpected}")
    return processes
