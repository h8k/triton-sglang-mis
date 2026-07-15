from __future__ import annotations

import http.client
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

import numpy as np

from .protocol import (
    decode_response,
    decode_server_timings,
    normalize_request_arrays,
    request_headers,
)


RPC_TIMING_NAMES = (
    "rpc_total_ns",
    "rpc_request_write_ns",
    "rpc_response_wait_ns",
    "rpc_response_read_ns",
    "server_read_decode_ns",
    "server_engine_ns",
    "server_encode_ns",
    "server_prewrite_ns",
    "rpc_attempts",
)
TRITON_RPC_TIMING_NAMES = ("proxy_pre_output_ns", *RPC_TIMING_NAMES)


@dataclass(frozen=True)
class RPCResponseError(RuntimeError):
    status: int
    message: str

    def __str__(self) -> str:
        return f"SGLang binary RPC returned HTTP {self.status}: {self.message}"


@dataclass(frozen=True)
class RPCTimings:
    total_ns: int
    request_write_ns: int
    response_wait_ns: int
    response_read_ns: int
    server_read_decode_ns: int
    server_engine_ns: int
    server_encode_ns: int
    server_prewrite_ns: int
    attempts: int

    def as_array(self) -> np.ndarray:
        return np.asarray(
            [
                self.total_ns,
                self.request_write_ns,
                self.response_wait_ns,
                self.response_read_ns,
                self.server_read_decode_ns,
                self.server_engine_ns,
                self.server_encode_ns,
                self.server_prewrite_ns,
                self.attempts,
            ],
            dtype=np.int64,
        )


class MISRPCClient:
    """Persistent binary HTTP client for one Triton Python-model instance."""

    def __init__(self, endpoint: str, timeout_seconds: float) -> None:
        parsed = urlsplit(endpoint)
        if parsed.scheme != "http" or not parsed.hostname:
            raise ValueError("RPC endpoint must be an http:// URL")
        if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
            raise ValueError("RPC endpoint must not contain a path, query, or fragment")
        self._host = parsed.hostname
        self._port = parsed.port or 80
        self._timeout_seconds = timeout_seconds
        self._connection: http.client.HTTPConnection | None = None

    def _connect(self) -> http.client.HTTPConnection:
        connection = self._connection
        if connection is None:
            connection = http.client.HTTPConnection(
                self._host, self._port, timeout=self._timeout_seconds
            )
            self._connection = connection
        return connection

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def healthy(self) -> bool:
        try:
            connection = self._connect()
            connection.request("GET", "/health")
            response = connection.getresponse()
            response.read()
            return response.status == 200
        except (OSError, http.client.HTTPException):
            self.close()
            return False

    def score(
        self,
        query_ids: np.ndarray,
        embeddings: np.ndarray,
        apply_softmax: bool,
    ) -> tuple[dict[str, np.ndarray], int]:
        outputs, timings = self.score_with_timings(query_ids, embeddings, apply_softmax)
        return outputs, timings.server_engine_ns

    def score_with_timings(
        self,
        query_ids: np.ndarray,
        embeddings: np.ndarray,
        apply_softmax: bool,
    ) -> tuple[dict[str, np.ndarray], RPCTimings]:
        query, embedding_array, embedding_dtype = normalize_request_arrays(
            query_ids, embeddings
        )
        headers = request_headers(
            query, embedding_array, embedding_dtype, apply_softmax
        )

        total_started_ns = time.perf_counter_ns()
        for attempt in range(2):
            connection = self._connect()
            try:
                write_started_ns = time.perf_counter_ns()
                connection.putrequest("POST", "/v1/score-binary")
                for name, value in headers.items():
                    connection.putheader(name, value)
                connection.endheaders()
                connection.send(memoryview(query).cast("B"))
                connection.send(memoryview(embedding_array).cast("B"))
                write_finished_ns = time.perf_counter_ns()
                response = connection.getresponse()
                headers_finished_ns = time.perf_counter_ns()
                body = response.read()
                read_finished_ns = time.perf_counter_ns()
                if response.status != 200:
                    raise RPCResponseError(
                        response.status, body.decode("utf-8", errors="replace")
                    )
                outputs, _server_ns = decode_response(response.headers, body)
                server_timings = decode_server_timings(response.headers)
                return outputs, RPCTimings(
                    total_ns=read_finished_ns - total_started_ns,
                    request_write_ns=write_finished_ns - write_started_ns,
                    response_wait_ns=headers_finished_ns - write_finished_ns,
                    response_read_ns=read_finished_ns - headers_finished_ns,
                    attempts=attempt + 1,
                    **server_timings,
                )
            except (OSError, http.client.HTTPException):
                self.close()
                if attempt == 1:
                    raise
        raise AssertionError("unreachable")
