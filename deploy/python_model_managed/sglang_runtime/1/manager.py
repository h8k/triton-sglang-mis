from __future__ import annotations

import os
import signal
import struct
import subprocess
import threading
import time
import urllib.request
from typing import Any

import triton_python_backend_utils as pb_utils


WIDTH = 1024
SCORE_CLASSES = 3


def _model_parameter(model_config: dict[str, Any], name: str, default: str) -> str:
    parameter = model_config.get("parameters", {}).get(name)
    if parameter is None:
        return default
    value = parameter.get("string_value")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


class ManagedSGLang:
    """Own one isolated SGLang process for the lifecycle controller model."""

    def __init__(self, model_config: dict[str, Any], model_name: str) -> None:
        self.model_name = model_name
        dependent_value = _model_parameter(model_config, "SGLANG_DEPENDENT_MODELS", "")
        self.dependent_models = [
            value.strip() for value in dependent_value.split(",") if value.strip()
        ]
        if self.model_name in self.dependent_models:
            raise ValueError("SGLANG_DEPENDENT_MODELS must not include this model")
        self.python = _model_parameter(
            model_config, "SGLANG_PYTHON", "/opt/sglang-runtime/bin/python"
        )
        self.shim = _model_parameter(
            model_config, "SGLANG_SHIM", "/opt/mis/sglang/shim.py"
        )
        self.engine_config = _model_parameter(
            model_config, "SGLANG_ENGINE_CONFIG", "/opt/mis/sglang/model.json"
        )
        self.startup_timeout = float(
            _model_parameter(model_config, "SGLANG_STARTUP_TIMEOUT", "900")
        )
        self.shutdown_timeout = float(
            _model_parameter(model_config, "SGLANG_SHUTDOWN_TIMEOUT", "35")
        )
        self.expected_python_version = _model_parameter(
            model_config, "EXPECTED_PYTHON_VERSION", "3.12"
        )
        self.expected_sglang_version = _model_parameter(
            model_config, "EXPECTED_SGLANG_VERSION", "0.5.14"
        )
        self.expected_tvm_ffi_version = _model_parameter(
            model_config, "EXPECTED_TVM_FFI_VERSION", "0.1.9"
        )
        self.host = os.environ.get("SGLANG_RPC_HOST", "127.0.0.1")
        self.port = int(os.environ.get("SGLANG_RPC_PORT", "19000"))
        self.process: subprocess.Popen[bytes] | None = None
        self._stopping = threading.Event()
        self._monitor_thread: threading.Thread | None = None

        if self.host not in {"127.0.0.1", "localhost"}:
            raise ValueError(
                "managed SGLang requires SGLANG_RPC_HOST to use container loopback"
            )
        if self.startup_timeout <= 0 or self.shutdown_timeout <= 0:
            raise ValueError("SGLang startup and shutdown timeouts must be positive")

    @property
    def health_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/health"

    def _healthy(self) -> bool:
        try:
            with urllib.request.urlopen(self.health_url, timeout=3) as response:
                return response.status == 200
        except OSError:
            return False

    def is_healthy(self) -> bool:
        process = self.process
        return bool(
            process is not None
            and process.poll() is None
            and not self._stopping.is_set()
            and self._healthy()
        )

    def _warmup(self) -> None:
        items = 300
        query = struct.pack("<10q", *range(100, 110))
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/score-binary",
            data=query + bytes(items * WIDTH * 2),
            method="POST",
            headers={
                "Content-Type": "application/octet-stream",
                "X-MIS-Query-Tokens": "10",
                "X-MIS-Items": str(items),
                "X-MIS-Width": str(WIDTH),
                "X-MIS-Embedding-Dtype": "bf16-bits",
                "X-MIS-Apply-Softmax": "1",
            },
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            if (
                response.status != 200
                or len(response.read()) != items * SCORE_CLASSES * 4
            ):
                raise RuntimeError("managed SGLang warmup failed")

    def start(self) -> None:
        for path, label in (
            (self.python, "SGLANG_PYTHON"),
            (self.shim, "SGLANG_SHIM"),
            (self.engine_config, "SGLANG_ENGINE_CONFIG"),
        ):
            if not os.path.isfile(path):
                raise RuntimeError(f"{label} does not exist: {path}")

        environment = os.environ.copy()
        environment["PATH"] = (
            f"{os.path.dirname(self.python)}:{environment.get('PATH', '')}"
        )
        environment["SGLANG_SHIM_HOST"] = "127.0.0.1"
        environment["SGLANG_SHIM_PORT"] = str(self.port)
        environment["SGLANG_PARENT_PID"] = str(os.getpid())
        environment["SGLANG_EXPECTED_PYTHON_VERSION"] = self.expected_python_version
        environment["SGLANG_EXPECTED_VERSION"] = self.expected_sglang_version
        environment["SGLANG_EXPECTED_TVM_FFI_VERSION"] = self.expected_tvm_ffi_version
        self._stopping.clear()
        self.process = subprocess.Popen(
            [self.python, self.shim, self.engine_config],
            env=environment,
            start_new_session=True,
        )

        try:
            deadline = time.monotonic() + self.startup_timeout
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(
                        "managed SGLang exited during startup "
                        f"(returncode={self.process.returncode})"
                    )
                if self._healthy():
                    self._warmup()
                    self._monitor_thread = threading.Thread(
                        target=self._monitor_process,
                        args=(self.process,),
                        name="managed-sglang-monitor",
                        daemon=True,
                    )
                    self._monitor_thread.start()
                    return
                time.sleep(0.5)
            raise RuntimeError(
                f"managed SGLang startup timed out after {self.startup_timeout:g}s"
            )
        except BaseException:
            self.stop()
            raise

    def _unload_model(self, model_name: str) -> None:
        for attempt in range(3):
            try:
                pb_utils.unload_model(model_name)
                self._wait_for_model_unload(model_name)
                return
            except Exception as error:
                pb_utils.Logger.log_error(
                    f"failed to unload {model_name} after managed SGLang exit "
                    f"(attempt {attempt + 1}/3): {error}"
                )
                time.sleep(0.5)

    @staticmethod
    def _model_stub_pids(model_name: str) -> list[int]:
        model_path = f"/models/{model_name}/".encode()
        pids = []
        try:
            entries = os.scandir("/proc")
        except FileNotFoundError:
            return pids
        with entries:
            for entry in entries:
                if not entry.name.isdigit():
                    continue
                try:
                    with open(
                        f"/proc/{entry.name}/cmdline", "rb", buffering=0
                    ) as command_file:
                        command = command_file.read()
                except (FileNotFoundError, PermissionError, ProcessLookupError):
                    continue
                if b"triton_python_backend_stub" in command and model_path in command:
                    pids.append(int(entry.name))
        return pids

    def _wait_for_model_unload(self, model_name: str) -> None:
        deadline = time.monotonic() + self.shutdown_timeout
        while time.monotonic() < deadline:
            if not self._model_stub_pids(model_name):
                return
            time.sleep(0.1)
        pids = self._model_stub_pids(model_name)
        if pids:
            pb_utils.Logger.log_error(
                f"timed out waiting for {model_name} Python stubs to exit: {pids}"
            )

    def _monitor_process(self, process: subprocess.Popen[bytes]) -> None:
        return_code = process.wait()
        if self._stopping.is_set():
            return
        pb_utils.Logger.log_error(
            "managed SGLang exited unexpectedly "
            f"(pid={process.pid}, returncode={return_code}); unloading dependents"
        )
        for model_name in [*self.dependent_models, self.model_name]:
            self._unload_model(model_name)

    def stop(self) -> None:
        self._stopping.set()
        process = self.process
        self.process = None
        if process is None:
            return
        if process.poll() is None:
            try:
                process.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=self.shutdown_timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pb_utils.Logger.log_error(
                        f"managed SGLang process group {process.pid} did not exit"
                    )
        monitor_thread = self._monitor_thread
        if (
            monitor_thread is not None
            and monitor_thread is not threading.current_thread()
        ):
            monitor_thread.join(timeout=2)
        self._monitor_thread = None
