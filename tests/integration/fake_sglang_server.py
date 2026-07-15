from __future__ import annotations

import argparse
from collections import deque
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np

from deploy.common.sglang.shim import decode_request, encode_response


MAX_CONTROL_BYTES = 16_384
FAULT_KINDS = {
    "close",
    "delay",
    "http_503",
    "invalid_prompt_tokens",
    "malformed_body",
    "wrong_items",
}


class FaultQueue:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._faults: deque[dict[str, Any]] = deque()
        self._applied = 0

    def replace(self, faults: object) -> None:
        if not isinstance(faults, list) or len(faults) > 100:
            raise ValueError("faults must be a list containing at most 100 entries")
        validated = []
        for fault in faults:
            if not isinstance(fault, dict) or fault.get("kind") not in FAULT_KINDS:
                raise ValueError("invalid fault kind")
            normalized = {"kind": fault["kind"]}
            if fault["kind"] == "delay":
                seconds = fault.get("seconds")
                if not isinstance(seconds, (int, float)) or not 0 < seconds <= 10:
                    raise ValueError("delay seconds must be in (0, 10]")
                normalized["seconds"] = float(seconds)
            validated.append(normalized)
        with self._lock:
            self._faults = deque(validated)
            self._applied = 0

    def pop(self) -> dict[str, Any] | None:
        with self._lock:
            if not self._faults:
                return None
            self._applied += 1
            return self._faults.popleft()

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {"remaining": len(self._faults), "applied": self._applied}


FAULTS = FaultQueue()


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
        try:
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            if body:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _json_reply(self, status: int, value: object) -> None:
        body = json.dumps(value, sort_keys=True).encode()
        self._reply(
            status,
            {
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
            },
            body,
        )

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._reply(200, {"Content-Length": "0"})
        elif self.path == "/control/faults":
            self._json_reply(200, FAULTS.snapshot())
        else:
            self._reply(404, {"Content-Length": "0"})

    def do_PUT(self) -> None:  # noqa: N802
        if self.path != "/control/faults":
            self._reply(404, {"Content-Length": "0"})
            return
        try:
            length = int(self.headers["Content-Length"])
            if not 1 <= length <= MAX_CONTROL_BYTES:
                raise ValueError("invalid control body length")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("control body must be an object")
            FAULTS.replace(payload.get("faults"))
            self._json_reply(200, FAULTS.snapshot())
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            self._json_reply(400, {"error": str(error)})

    def _close_without_response(self) -> None:
        self.close_connection = True
        try:
            self.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.connection.close()

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/score-binary":
            self._reply(404, {"Content-Length": "0"})
            return
        try:
            length = int(self.headers["Content-Length"])
            query, embeddings, apply_softmax = decode_request(
                self.headers, self.rfile.read(length)
            )
            fault = FAULTS.pop()
            if fault is not None and fault["kind"] == "close":
                self._close_without_response()
                return
            if fault is not None and fault["kind"] == "delay":
                time.sleep(fault["seconds"])
            if fault is not None and fault["kind"] == "http_503":
                body = b"injected downstream unavailable"
                self._reply(
                    503,
                    {"Content-Type": "text/plain", "Content-Length": str(len(body))},
                    body,
                )
                return

            scores = np.empty((embeddings.shape[0], 3), dtype=np.float32)
            scores[:, 0] = 0.25 if apply_softmax else -1.0
            scores[:, 1] = 0.75 if apply_softmax else 0.0
            scores[:, 2] = 0.0 if apply_softmax else 1.0
            headers, body = encode_response(scores, int(query.size), 1)
            if fault is not None and fault["kind"] == "malformed_body":
                body = body[:-4]
                headers["Content-Length"] = str(len(body))
            elif fault is not None and fault["kind"] == "wrong_items":
                headers["X-MIS-Items"] = str(embeddings.shape[0] + 1)
            elif fault is not None and fault["kind"] == "invalid_prompt_tokens":
                headers["X-MIS-Prompt-Tokens"] = "not-an-integer"
            self._reply(200, headers, body)
        except (KeyError, TypeError, ValueError) as error:
            body = str(error).encode()
            self._reply(
                400,
                {
                    "Content-Type": "text/plain",
                    "Content-Length": str(len(body)),
                },
                body,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=19000)
    args = parser.parse_args()
    server = Server((args.host, args.port), Handler)
    print(f"fake SGLang ready on {args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
