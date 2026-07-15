from __future__ import annotations

import http.client
import json
import threading

import numpy as np
import pytest

from rpc_transport.protocol import SCORE_CLASSES, request_headers
from tests.integration.fake_sglang_server import FAULTS, FaultQueue, Handler, Server


def binary_request() -> tuple[dict[str, str], bytes]:
    query = np.arange(10, dtype="<i8")
    embeddings = np.zeros((3, 1024), dtype="<u2")
    headers = request_headers(query, embeddings, "bf16-bits", True)
    return headers, query.tobytes() + embeddings.tobytes()


@pytest.fixture
def fault_server() -> tuple[str, int]:
    FAULTS.replace([])
    server = Server(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield "127.0.0.1", server.server_port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        FAULTS.replace([])


def test_fault_queue_is_bounded_validated_and_ordered() -> None:
    queue = FaultQueue()
    queue.replace([{"kind": "close"}, {"kind": "delay", "seconds": 0.1}])

    assert queue.snapshot() == {"remaining": 2, "applied": 0}
    assert queue.pop() == {"kind": "close"}
    assert queue.pop() == {"kind": "delay", "seconds": 0.1}
    assert queue.pop() is None
    assert queue.snapshot() == {"remaining": 0, "applied": 2}


@pytest.mark.parametrize(
    "faults",
    (
        "not-a-list",
        [{"kind": "unknown"}],
        [{"kind": "delay", "seconds": 0}],
        [{"kind": "delay", "seconds": 11}],
        [{"kind": "close"}] * 101,
    ),
)
def test_fault_queue_rejects_invalid_configuration(faults: object) -> None:
    with pytest.raises(ValueError):
        FaultQueue().replace(faults)


def test_control_endpoint_injects_connection_close_then_recovers(
    fault_server: tuple[str, int],
) -> None:
    host, port = fault_server
    connection = http.client.HTTPConnection(host, port, timeout=2)
    control = json.dumps({"faults": [{"kind": "close"}]})
    connection.request(
        "PUT",
        "/control/faults",
        body=control,
        headers={"Content-Type": "application/json"},
    )
    response = connection.getresponse()
    assert response.status == 200
    assert json.loads(response.read()) == {"applied": 0, "remaining": 1}

    headers, body = binary_request()
    connection.request("POST", "/v1/score-binary", body=body, headers=headers)
    with pytest.raises(http.client.RemoteDisconnected):
        connection.getresponse()
    connection.close()

    connection = http.client.HTTPConnection(host, port, timeout=2)
    connection.request("POST", "/v1/score-binary", body=body, headers=headers)
    response = connection.getresponse()
    assert response.status == 200
    assert len(response.read()) == 3 * SCORE_CLASSES * 4
    connection.close()


def test_malformed_body_fault_preserves_declared_item_count(
    fault_server: tuple[str, int],
) -> None:
    host, port = fault_server
    FAULTS.replace([{"kind": "malformed_body"}])
    headers, body = binary_request()
    connection = http.client.HTTPConnection(host, port, timeout=2)
    connection.request("POST", "/v1/score-binary", body=body, headers=headers)
    response = connection.getresponse()

    assert response.status == 200
    assert response.getheader("X-MIS-Items") == "3"
    assert len(response.read()) == 3 * SCORE_CLASSES * 4 - 4
    connection.close()
