from __future__ import annotations

import argparse
import asyncio
import atexit
import importlib.util
import json
import os
import signal
import sys
import threading
import time
import traceback
from concurrent.futures import TimeoutError as FutureTimeoutError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from rpc_transport.protocol import (
    HEADER_ENCODE_NS,
    HEADER_PREWRITE_NS,
    HEADER_READ_DECODE_NS,
    decode_request,
    encode_response,
)


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128


class _Parameters:
    def __init__(self, args: argparse.Namespace) -> None:
        self._args = args

    def get_int(self, name: str, default: int, *, minimum: int | None = None) -> int:
        values = {
            "MAX_ITEMS_PER_REQUEST": self._args.max_items,
            "MAX_QUERY_TOKENS": self._args.max_query_tokens,
        }
        value = int(values.get(name, default))
        if minimum is not None and value < minimum:
            raise ValueError(f"{name} must be at least {minimum}")
        return value

    def get_bool(self, name: str, default: bool) -> bool:
        if name == "VALIDATE_FINITE_EMBEDDINGS":
            return bool(self._args.validate_finite_embeddings)
        return default


class BinaryScoreService:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.stopping = False
        self.engine: Any | None = None
        self.httpd: _Server | None = None
        self.http_thread: threading.Thread | None = None

    @staticmethod
    def _load_adapter(path: str) -> Any:
        spec = importlib.util.spec_from_file_location("_mis_binary_adapter", path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load adapter from {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def initialize(self) -> None:
        with open(self.args.engine_config, encoding="utf-8") as config_file:
            engine_config = json.load(config_file)
        adapter_module = self._load_adapter(self.args.adapter)
        validate = getattr(adapter_module, "validate_engine_config", None)
        context = {
            "engine_config": engine_config,
            "model_dir": str(Path(self.args.adapter).resolve().parent),
            "parameters": _Parameters(self.args),
        }
        if validate is not None:
            validate(engine_config, context)

        from sglang import Engine

        print("[mis-binary] Initializing SGLang Engine", flush=True)
        self.engine = Engine(**engine_config)
        self.loop = self.engine.loop
        self.adapter = adapter_module.SGLangAdapter(self.engine, context)

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        service = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            # Headers and the small score body are written separately. Without
            # TCP_NODELAY, sub-MSS responses can hit the Nagle/delayed-ACK
            # interaction and spend about 40 ms in response.read().
            disable_nagle_algorithm = True

            def log_message(self, format_string: str, *args: Any) -> None:
                del format_string, args

            def _write(self, status: int, headers: dict[str, str], body: bytes) -> None:
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def _error(self, status: int, message: str) -> None:
                body = message.encode("utf-8", errors="replace")
                self._write(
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
                    return
                if service.stopping:
                    self._error(503, "stopping")
                    return
                self._write(200, {"Content-Length": "0"}, b"")

            def do_POST(self) -> None:  # noqa: N802
                handler_started_ns = time.perf_counter_ns()
                if self.path != "/v1/score-binary":
                    self._error(404, "not found")
                    return
                if service.stopping:
                    self._error(503, "stopping")
                    return
                try:
                    content_length = int(self.headers.get("Content-Length", "-1"))
                    if content_length < 0:
                        raise ValueError("Content-Length is required")
                    if content_length > service.args.max_body_bytes:
                        raise ValueError("request body exceeds configured byte limit")
                    body = self.rfile.read(content_length)
                    inputs = decode_request(
                        self.headers,
                        body,
                        max_query_tokens=service.args.max_query_tokens,
                        max_items=service.args.max_items,
                        expected_width=service.args.embedding_width,
                        max_body_bytes=service.args.max_body_bytes,
                    )
                    read_decode_finished_ns = time.perf_counter_ns()
                    started_ns = time.perf_counter_ns()
                    future = asyncio.run_coroutine_threadsafe(
                        service.adapter.execute(inputs), service.loop
                    )
                    try:
                        outputs = future.result(
                            timeout=service.args.request_timeout_seconds
                        )
                    except FutureTimeoutError:
                        future.cancel()
                        raise TimeoutError("SGLang request timed out") from None
                    server_ns = time.perf_counter_ns() - started_ns
                    encode_started_ns = time.perf_counter_ns()
                    headers, response_body = encode_response(outputs, server_ns)
                    encode_finished_ns = time.perf_counter_ns()
                    headers[HEADER_READ_DECODE_NS] = str(
                        read_decode_finished_ns - handler_started_ns
                    )
                    headers[HEADER_ENCODE_NS] = str(
                        encode_finished_ns - encode_started_ns
                    )
                    headers[HEADER_PREWRITE_NS] = str(
                        encode_finished_ns - handler_started_ns
                    )
                    self._write(200, headers, response_body)
                except (ValueError, KeyError) as error:
                    self._error(400, str(error))
                except TimeoutError as error:
                    self._error(504, str(error))
                except BaseException:
                    error_text = traceback.format_exc()
                    print(error_text, file=sys.stderr, flush=True)
                    self._error(500, error_text)

        return Handler

    def request_stop(self, signum: int, frame: Any) -> None:
        del signum, frame
        if self.stopping:
            return
        self.stopping = True
        self.loop.call_soon_threadsafe(self.loop.stop)

    def run(self) -> None:
        self.httpd = _Server((self.args.host, self.args.port), self._handler())
        self.http_thread = threading.Thread(
            target=self.httpd.serve_forever, name="mis-binary-http", daemon=True
        )
        self.http_thread.start()
        print(
            f"[mis-binary] Ready on http://{self.args.host}:{self.args.port}",
            flush=True,
        )
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def shutdown(self) -> None:
        self.stopping = True
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
        if self.http_thread is not None:
            self.http_thread.join(timeout=5)
        if self.engine is not None:
            try:
                self.engine.shutdown()
            finally:
                try:
                    atexit.unregister(self.engine.shutdown)
                except BaseException:
                    pass
        print("[mis-binary] Shutdown complete", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=19000)
    parser.add_argument("--engine-config", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--embedding-width", type=int, default=1024)
    parser.add_argument("--max-query-tokens", type=int, default=4096)
    parser.add_argument("--max-items", type=int, default=8192)
    parser.add_argument("--max-body-bytes", type=int, default=128 * 1024 * 1024)
    parser.add_argument("--request-timeout-seconds", type=float, default=120.0)
    parser.add_argument("--validate-finite-embeddings", action="store_true")
    return parser.parse_args()


def main() -> None:
    service = BinaryScoreService(parse_args())
    exit_code = 0
    try:
        service.initialize()
        signal.signal(signal.SIGTERM, service.request_stop)
        signal.signal(signal.SIGINT, service.request_stop)
        service.run()
    except BaseException:
        print(traceback.format_exc(), file=sys.stderr, flush=True)
        exit_code = 1
    finally:
        service.shutdown()
    os._exit(exit_code)


if __name__ == "__main__":
    main()
