from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compatibility runner for the split pytest suites."
    )
    parser.add_argument("--url", default="localhost:18000")
    parser.add_argument("--grpc-url", default="localhost:18001")
    parser.add_argument("--model", default="sglang_mis")
    parser.add_argument("--metrics-url", default="http://localhost:18002/metrics")
    parser.add_argument("--model-repository", type=Path)
    parser.add_argument("--server-log", type=Path)
    parser.add_argument("--triton-pid", type=int)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--items", type=int, default=300)
    parser.add_argument("--inflight-items", type=int, default=1200)
    parser.add_argument("--worker-crash-items", type=int, default=8000)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--settle-seconds", type=float, default=6.0)
    parser.add_argument("--test-worker-crash", action="store_true")
    parser.add_argument("--leave-loaded", action="store_true")
    return parser.parse_args()


def append_option(command: list[str], name: str, value: object | None) -> None:
    if value is not None:
        command.extend([name, str(value)])


def main() -> None:
    args = parse_args()
    tests_root = Path(__file__).resolve().parent
    suites = [
        tests_root / "functional",
        tests_root / "metrics",
        tests_root / "lifecycle",
    ]
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-sv",
        "--run-integration",
        "--url",
        args.url,
        "--model",
        args.model,
        "--grpc-url",
        args.grpc_url,
        "--metrics-url",
        args.metrics_url,
        "--cycles",
        str(args.cycles),
        "--concurrency",
        str(args.concurrency),
        "--items",
        str(args.items),
        "--inflight-items",
        str(args.inflight_items),
        "--worker-crash-items",
        str(args.worker_crash_items),
        "--timeout",
        str(args.timeout),
        "--settle-seconds",
        str(args.settle_seconds),
    ]
    append_option(command, "--model-repository", args.model_repository)
    append_option(command, "--server-log", args.server_log)
    append_option(command, "--triton-pid", args.triton_pid)
    if args.test_worker_crash:
        command.append("--fault-injection")
        suites.append(tests_root / "fault")
    if args.leave_loaded:
        command.append("--keep-model-loaded")
    command.extend(str(path) for path in suites)
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
