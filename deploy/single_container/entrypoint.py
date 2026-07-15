#!/usr/bin/env python3
"""Start and stop SGLang and Triton as one container unit."""

import os
import signal
import struct
import subprocess
import time
import urllib.request


children: list[subprocess.Popen[bytes]] = []
stopping = False


def start(
    command: list[str], env: dict[str, str] | None = None
) -> subprocess.Popen[bytes]:
    process = subprocess.Popen(command, env=env, start_new_session=True)
    children.append(process)
    return process


def kill(process: subprocess.Popen[bytes], sig: signal.Signals) -> None:
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


def healthy() -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:19000/health", timeout=3) as r:
            return r.status == 200
    except OSError:
        return False


def warmup() -> None:
    items = 300
    query = struct.pack("<10q", *range(100, 110))
    request = urllib.request.Request(
        "http://127.0.0.1:19000/v1/score-binary",
        data=query + bytes(items * 1024 * 2),
        method="POST",
        headers={
            "Content-Type": "application/octet-stream",
            "X-MIS-Query-Tokens": "10",
            "X-MIS-Items": str(items),
            "X-MIS-Width": "1024",
            "X-MIS-Embedding-Dtype": "bf16-bits",
            "X-MIS-Apply-Softmax": "1",
        },
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        if response.status != 200 or len(response.read()) != items * 3 * 4:
            raise RuntimeError("warmup failed")


def stop(*_: object) -> None:
    global stopping
    stopping = True
    for process in reversed(children):
        if process.poll() is None:
            kill(process, signal.SIGTERM)
    deadline = time.monotonic() + 35
    for process in reversed(children):
        try:
            process.wait(max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            kill(process, signal.SIGKILL)


def main() -> int:
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    sglang_python = "/opt/sglang-runtime/bin/python"
    env = os.environ.copy()
    env["PATH"] = f"{os.path.dirname(sglang_python)}:{env['PATH']}"
    sglang = start(
        [sglang_python, "/opt/mis/sglang/shim.py", "/opt/mis/sglang/model.json"],
        env,
    )

    for _ in range(450):
        if stopping:
            return 0
        if sglang.poll() is not None:
            return 1
        if healthy():
            break
        time.sleep(2)
    else:
        raise RuntimeError("SGLang startup timed out")

    warmup()
    triton = start(
        [
            "/opt/tritonserver/bin/tritonserver",
            "--model-repository=/models",
            "--model-control-mode=explicit",
            "--load-model=sglang_mis_rpc",
            "--strict-readiness=true",
            "--exit-timeout-secs=30",
            "--allow-gpu-metrics=false",
        ]
    )

    failures = 0
    while not stopping and sglang.poll() is None and triton.poll() is None:
        failures = 0 if healthy() else failures + 1
        if failures == 3:
            return 1
        time.sleep(5)
    return 0 if stopping else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        stop()
