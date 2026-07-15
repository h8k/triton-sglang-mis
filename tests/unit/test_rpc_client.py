from __future__ import annotations

import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from rpc_transport.http_client import MISRPCClient
from rpc_transport.protocol import (
    HEADER_ENCODE_NS,
    HEADER_PREWRITE_NS,
    HEADER_READ_DECODE_NS,
    decode_request,
    encode_response,
)


def test_binary_score_schema_and_stale_connection_retry() -> None:
    received: list[object] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format_string: str, *args: object) -> None:
            del format_string, args

        def do_POST(self) -> None:  # noqa: N802
            if not received:
                # Emulate an upstream keep-alive connection closed between calls.
                received.append({"disconnected": True})
                self.connection.shutdown(socket.SHUT_RDWR)
                self.connection.close()
                return
            body = self.rfile.read(int(self.headers["Content-Length"]))
            inputs = decode_request(
                self.headers,
                body,
                max_query_tokens=32,
                max_items=32,
                expected_width=1024,
                max_body_bytes=1024 * 1024,
            )
            received.append(inputs)
            headers, response = encode_response(
                {
                    "SCORES": np.asarray([[0.25, 0.5, 0.75]], dtype=np.float32),
                    "PROMPT_TOKENS": np.asarray([13], dtype=np.int64),
                },
                123,
            )
            headers[HEADER_READ_DECODE_NS] = "11"
            headers[HEADER_ENCODE_NS] = "12"
            headers[HEADER_PREWRITE_NS] = "146"
            self.send_response(200)
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(response)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = MISRPCClient(f"http://127.0.0.1:{server.server_port}", 2)
    try:
        bf16_one = np.asarray([[0x3F80] * 1024], dtype=np.uint16)
        outputs, timings = client.score_with_timings(
            np.asarray([101, 102], dtype=np.int64), bf16_one, True
        )
        _outputs_again, adapter_ns = client.score(
            np.asarray([101, 102], dtype=np.int64), bf16_one, True
        )
    finally:
        client.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert adapter_ns == 123
    assert timings.attempts == 2
    assert timings.server_read_decode_ns == 11
    assert timings.server_engine_ns == 123
    assert timings.server_encode_ns == 12
    assert timings.server_prewrite_ns == 146
    assert timings.total_ns >= timings.request_write_ns
    np.testing.assert_array_equal(outputs["PROMPT_TOKENS"], [13])
    np.testing.assert_allclose(outputs["SCORES"], [[0.25, 0.5, 0.75]])
    inputs = received[1]
    np.testing.assert_array_equal(inputs["QUERY_IDS"], [101, 102])
    np.testing.assert_array_equal(inputs["ITEM_EMBEDS_BF16_BITS"], bf16_one)
    np.testing.assert_array_equal(inputs["APPLY_SOFTMAX"], [True])
