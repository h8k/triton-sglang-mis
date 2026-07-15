from __future__ import annotations

import asyncio
import importlib.metadata
import json
import os
import signal
import sys
import threading
import time
import traceback
from concurrent.futures import TimeoutError as FutureTimeoutError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping

import numpy as np


WIDTH = 1024
SCORE_CLASSES = 3
MAX_ITEMS = 500
MAX_QUERY_TOKENS = 4096
PLACEHOLDER_TOKEN_ID = 50
REQUEST_TIMEOUT_SECONDS = 120
HEALTH_TIMEOUT_SECONDS = 2
MAX_BODY_BYTES = MAX_QUERY_TOKENS * 8 + MAX_ITEMS * WIDTH * 2

_engine: Any = None
_loop: asyncio.AbstractEventLoop | None = None
_stopping = False
_engine_failure: str | None = None
_health_lock = threading.Lock()
_items_cache: dict[int, list[list[int]]] = {}


def _mark_engine_failed(message: str) -> None:
    global _engine_failure
    with _health_lock:
        _engine_failure = message


def _mark_engine_healthy() -> None:
    global _engine_failure
    with _health_lock:
        _engine_failure = None


def _health_error() -> str | None:
    if _stopping:
        return "stopping"
    if _engine is None or _loop is None:
        return "engine is not initialized"
    with _health_lock:
        failure = _engine_failure
    if failure is not None:
        return failure
    if _loop.is_closed() or not _loop.is_running():
        return "engine loop is not running"

    heartbeat = threading.Event()
    try:
        _loop.call_soon_threadsafe(heartbeat.set)
    except RuntimeError:
        return "engine loop rejected health heartbeat"
    if not heartbeat.wait(HEALTH_TIMEOUT_SECONDS):
        return "engine loop health heartbeat timed out"
    return None


def _int_header(
    headers: Mapping[str, str], name: str, minimum: int, maximum: int
) -> int:
    value = headers.get(name)
    if value is None:
        raise ValueError(f"missing {name}")
    parsed = int(value)
    if not minimum <= parsed <= maximum:
        raise ValueError(f"invalid {name}")
    return parsed


def decode_request(
    headers: Mapping[str, str], body: bytes
) -> tuple[np.ndarray, np.ndarray, bool]:
    query_tokens = _int_header(headers, "X-MIS-Query-Tokens", 1, MAX_QUERY_TOKENS)
    items = _int_header(headers, "X-MIS-Items", 1, MAX_ITEMS)
    width = _int_header(headers, "X-MIS-Width", WIDTH, WIDTH)
    if headers.get("X-MIS-Embedding-Dtype") != "bf16-bits":
        raise ValueError("only bf16-bits embeddings are supported")
    softmax = headers.get("X-MIS-Apply-Softmax")
    if softmax not in {"0", "1"}:
        raise ValueError("invalid X-MIS-Apply-Softmax")

    query_bytes = query_tokens * 8
    expected_bytes = query_bytes + items * width * 2
    if len(body) != expected_bytes:
        raise ValueError("request body size mismatch")
    query = np.frombuffer(body, dtype="<i8", count=query_tokens)
    embeddings = np.frombuffer(
        body, dtype="<u2", count=items * width, offset=query_bytes
    ).reshape(items, width)
    if np.any((embeddings & np.uint16(0x7F80)) == np.uint16(0x7F80)):
        raise ValueError("embeddings contain NaN or infinity")
    return query, embeddings, softmax == "1"


def encode_response(
    scores: np.ndarray, prompt_tokens: int, server_ns: int
) -> tuple[dict[str, str], bytes]:
    scores = np.ascontiguousarray(scores, dtype="<f4")
    if scores.ndim != 2 or scores.shape[1] != SCORE_CLASSES:
        raise RuntimeError("unexpected score shape")
    if not np.isfinite(scores).all():
        raise RuntimeError("SGLang returned non-finite scores")
    body = scores.tobytes()
    return {
        "Content-Type": "application/octet-stream",
        "Content-Length": str(len(body)),
        "X-MIS-Items": str(scores.shape[0]),
        "X-MIS-Prompt-Tokens": str(prompt_tokens),
        "X-MIS-Server-Ns": str(server_ns),
    }, body


async def _score(
    query: np.ndarray, embedding_bits: np.ndarray, apply_softmax: bool
) -> tuple[np.ndarray, int]:
    import torch

    embeddings = torch.from_numpy(embedding_bits).view(torch.bfloat16)
    count = embeddings.shape[0]
    items = _items_cache.get(count)
    if items is None:
        items = [[PLACEHOLDER_TOKEN_ID] for _ in range(count)]
        _items_cache[count] = items
    result = await _engine.async_score(
        query=query.tolist(),
        items=items,
        embed_override_token_id=PLACEHOLDER_TOKEN_ID,
        item_embed_overrides=[[row] for row in embeddings.unbind(0)],
        apply_softmax=apply_softmax,
    )
    return np.asarray(result.scores), int(result.prompt_tokens)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def log_message(self, format_string: str, *args: Any) -> None:
        del format_string, args

    def _reply(self, status: int, headers: dict[str, str], body: bytes = b"") -> None:
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _error(self, status: int, message: str) -> None:
        body = message.encode("utf-8", errors="replace")
        self._reply(
            status,
            {
                "Content-Type": "text/plain; charset=utf-8",
                "Content-Length": str(len(body)),
            },
            body,
        )

    def do_GET(self) -> None:  # noqa: N802
        if self.path != "/health":
            self._error(404, "not found")
        else:
            error = _health_error()
            if error is None:
                self._reply(200, {"Content-Length": "0"})
            else:
                self._error(503, error)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/score-binary":
            self._error(404, "not found")
            return
        if _stopping:
            self._error(503, "stopping")
            return
        try:
            content_length = _int_header(
                self.headers, "Content-Length", 1, MAX_BODY_BYTES
            )
            query, embeddings, apply_softmax = decode_request(
                self.headers, self.rfile.read(content_length)
            )
            started_ns = time.perf_counter_ns()
            if _loop is None:
                raise RuntimeError("engine loop is unavailable")
            try:
                future = asyncio.run_coroutine_threadsafe(
                    _score(query, embeddings, apply_softmax), _loop
                )
                scores, prompt_tokens = future.result(REQUEST_TIMEOUT_SECONDS)
            except FutureTimeoutError:
                future.cancel()
                _mark_engine_failed("SGLang request timed out")
                raise TimeoutError("SGLang request timed out") from None
            except Exception as error:
                _mark_engine_failed("SGLang engine request failed")
                raise RuntimeError("SGLang engine request failed") from error
            try:
                headers, body = encode_response(
                    scores, prompt_tokens, time.perf_counter_ns() - started_ns
                )
            except Exception as error:
                _mark_engine_failed("SGLang engine returned an invalid response")
                raise RuntimeError(
                    "SGLang engine returned an invalid response"
                ) from error
            _mark_engine_healthy()
            self._reply(200, headers, body)
        except ValueError as error:
            self._error(400, str(error))
        except TimeoutError as error:
            self._error(504, str(error))
        except Exception:
            traceback.print_exc(file=sys.stderr)
            self._error(500, "internal error")


def _request_stop(signum: int, frame: Any) -> None:
    del signum, frame
    global _stopping
    _stopping = True
    if _loop is not None:
        _loop.call_soon_threadsafe(_loop.stop)


def _monitor_parent(expected_parent_pid: int) -> None:
    while not _stopping:
        if os.getppid() != expected_parent_pid:
            print("SGLang shim parent exited; stopping", file=sys.stderr, flush=True)
            _request_stop(0, None)
            return
        time.sleep(1)


def _pid_is_running(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as stat_file:
            return stat_file.read().split()[2] != "Z"
    except (OSError, IndexError):
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True


def _monitor_engine_children(child_pids: set[int]) -> None:
    while True:
        if _stopping:
            return
        dead_pids = {pid for pid in child_pids if not _pid_is_running(pid)}
        if dead_pids:
            # Engine.shutdown() intentionally terminates these children. The
            # signal handler may set _stopping while this health pass is
            # collecting PID state, so check it again before reporting a
            # failure.
            if _stopping:
                return
            message = f"SGLang child process failure; dead pids={sorted(dead_pids)}"
            _mark_engine_failed(message)
            print(message, file=sys.stderr, flush=True)
            _request_stop(0, None)
            return
        time.sleep(0.5)


def _validate_runtime_versions() -> None:
    expected = {
        "Python": (
            f"{sys.version_info.major}.{sys.version_info.minor}",
            os.environ.get("SGLANG_EXPECTED_PYTHON_VERSION"),
        ),
        "SGLang": (
            importlib.metadata.version("sglang"),
            os.environ.get("SGLANG_EXPECTED_VERSION"),
        ),
        "apache-tvm-ffi": (
            importlib.metadata.version("apache-tvm-ffi"),
            os.environ.get("SGLANG_EXPECTED_TVM_FFI_VERSION"),
        ),
    }
    mismatches = [
        f"{name} expected {wanted}, got {actual}"
        for name, (actual, wanted) in expected.items()
        if wanted is not None and actual != wanted
    ]
    if mismatches:
        raise RuntimeError("unsupported isolated runtime: " + "; ".join(mismatches))


def main() -> None:
    global _engine, _loop
    if len(sys.argv) != 2:
        raise SystemExit("usage: sglang_shim.py MODEL_JSON")
    host = os.environ.get("SGLANG_SHIM_HOST", "127.0.0.1")
    port = int(os.environ.get("SGLANG_SHIM_PORT", "19000"))
    with open(sys.argv[1], encoding="utf-8") as config_file:
        engine_config = json.load(config_file)
    if engine_config.get("enable_mis") is not True:
        raise ValueError("engine config must enable MIS")

    parent_pid_value = os.environ.get("SGLANG_PARENT_PID")
    if parent_pid_value is not None:
        parent_pid = int(parent_pid_value)
        if parent_pid <= 1:
            raise ValueError("SGLANG_PARENT_PID must identify a non-init process")
        threading.Thread(
            target=_monitor_parent,
            args=(parent_pid,),
            name="sglang-parent-monitor",
            daemon=True,
        ).start()

    _validate_runtime_versions()
    from sglang import Engine

    server: Server | None = None
    exit_code = 0
    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)
    try:
        _engine = Engine(**engine_config)
        _loop = _engine.loop
        child_pids = {int(pid) for pid in _engine.get_all_child_pids()}
        if not child_pids:
            raise RuntimeError(
                "SGLang did not expose scheduler/detokenizer child processes"
            )
        threading.Thread(
            target=_monitor_engine_children,
            args=(child_pids,),
            name="sglang-child-monitor",
            daemon=True,
        ).start()
        if not _stopping:
            server = Server((host, port), Handler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            print(f"standalone SGLang shim ready on {host}:{port}", flush=True)
            asyncio.set_event_loop(_loop)
            _loop.run_forever()
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        exit_code = 1
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        if _engine is not None:
            try:
                _engine.shutdown()
            except Exception:
                traceback.print_exc(file=sys.stderr)
    os._exit(exit_code)


if __name__ == "__main__":
    main()
