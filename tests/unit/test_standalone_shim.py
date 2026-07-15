from __future__ import annotations

import asyncio
import http.client
import threading

import numpy as np
import pytest

import deploy.common.sglang.shim as shim
from deploy.common.sglang.shim import (
    MAX_ITEMS,
    SCORE_CLASSES,
    WIDTH,
    decode_request,
    encode_response,
)
from rpc_transport.protocol import decode_response, request_headers


def request() -> tuple[dict[str, str], bytes, np.ndarray, np.ndarray]:
    query = np.arange(10, dtype="<i8")
    embeddings = np.zeros((3, WIDTH), dtype="<u2")
    headers = request_headers(query, embeddings, "bf16-bits", True)
    return headers, query.tobytes() + embeddings.tobytes(), query, embeddings


def test_standalone_shim_decodes_existing_bf16_wire_contract() -> None:
    headers, body, expected_query, expected_embeddings = request()
    query, embeddings, apply_softmax = decode_request(headers, body)

    np.testing.assert_array_equal(query, expected_query)
    np.testing.assert_array_equal(embeddings, expected_embeddings)
    assert apply_softmax is True


def test_standalone_shim_response_is_compatible_with_existing_client() -> None:
    scores = np.arange(9, dtype=np.float32).reshape(3, SCORE_CLASSES)
    headers, body = encode_response(scores, prompt_tokens=10, server_ns=123)
    outputs, server_ns = decode_response(headers, body)

    np.testing.assert_array_equal(outputs["SCORES"], scores)
    assert outputs["PROMPT_TOKENS"].item() == 10
    assert server_ns == 123


@pytest.mark.parametrize(
    ("header", "value"),
    (
        ("X-MIS-Items", str(MAX_ITEMS + 1)),
        ("X-MIS-Width", "768"),
        ("X-MIS-Embedding-Dtype", "fp32"),
        ("X-MIS-Apply-Softmax", "2"),
    ),
)
def test_standalone_shim_rejects_out_of_contract_headers(
    header: str, value: str
) -> None:
    headers, body, _, _ = request()
    headers[header] = value
    with pytest.raises(ValueError):
        decode_request(headers, body)


def test_standalone_shim_rejects_truncated_body() -> None:
    headers, body, _, _ = request()
    with pytest.raises(ValueError, match="body size"):
        decode_request(headers, body[:-1])


def test_standalone_shim_rejects_non_finite_bf16() -> None:
    headers, body, query, embeddings = request()
    embeddings[0, 0] = np.uint16(0x7F80)
    body = query.tobytes() + embeddings.tobytes()
    with pytest.raises(ValueError, match="NaN or infinity"):
        decode_request(headers, body)


def test_health_requires_initialized_running_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shim, "_stopping", False)
    monkeypatch.setattr(shim, "_engine", None)
    monkeypatch.setattr(shim, "_loop", None)
    monkeypatch.setattr(shim, "_engine_failure", None)

    assert shim._health_error() == "engine is not initialized"


def test_health_uses_event_loop_heartbeat(monkeypatch: pytest.MonkeyPatch) -> None:
    loop = asyncio.new_event_loop()
    ready = threading.Event()
    loop.call_soon(ready.set)
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    assert ready.wait(2)
    monkeypatch.setattr(shim, "_stopping", False)
    monkeypatch.setattr(shim, "_engine", object())
    monkeypatch.setattr(shim, "_loop", loop)
    monkeypatch.setattr(shim, "_engine_failure", None)
    try:
        assert shim._health_error() is None
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2)
        loop.close()


def test_health_latches_engine_failure_until_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shim, "_stopping", False)
    monkeypatch.setattr(shim, "_engine", object())
    monkeypatch.setattr(shim, "_loop", asyncio.new_event_loop())
    monkeypatch.setattr(shim, "_engine_failure", None)

    shim._mark_engine_failed("SGLang request timed out")
    assert shim._health_error() == "SGLang request timed out"
    shim._mark_engine_healthy()
    assert shim._health_error() == "engine loop is not running"
    shim._loop.close()


def test_engine_request_failure_makes_health_endpoint_unhealthy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_score(*args: object) -> tuple[np.ndarray, int]:
        del args
        raise RuntimeError("engine unavailable")

    loop = asyncio.new_event_loop()
    ready = threading.Event()
    loop.call_soon(ready.set)
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    assert ready.wait(2)
    monkeypatch.setattr(shim, "_stopping", False)
    monkeypatch.setattr(shim, "_engine", object())
    monkeypatch.setattr(shim, "_loop", loop)
    monkeypatch.setattr(shim, "_engine_failure", None)
    monkeypatch.setattr(shim, "_score", fail_score)

    server = shim.Server(("127.0.0.1", 0), shim.Handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=2)
    try:
        headers, body, _, _ = request()
        connection.request("POST", "/v1/score-binary", body=body, headers=headers)
        response = connection.getresponse()
        response.read()
        assert response.status == 500

        connection.request("GET", "/health")
        response = connection.getresponse()
        assert response.status == 503
        assert response.read() == b"SGLang engine request failed"
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(timeout=2)
        loop.close()
