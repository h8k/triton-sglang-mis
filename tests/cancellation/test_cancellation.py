from __future__ import annotations

import queue
import time

import numpy as np
import pytest
import tritonclient.grpc as grpcclient
from tritonclient.utils import InferenceServerException

from common.config import TestSettings
from common.observability import metric_value, wait_metric_at_least
from common.triton import infer_once
from rpc_transport.protocol import SCORE_CLASSES


pytestmark = [
    pytest.mark.integration,
    pytest.mark.gpu,
    pytest.mark.cancellation,
]


def wait_for_inflight_zero(settings: TestSettings) -> None:
    deadline = time.monotonic() + settings.timeout
    while time.monotonic() < deadline:
        if metric_value(settings.metrics_url, "sglang_backend_inflight_requests") == 0:
            return
        time.sleep(0.05)
    raise TimeoutError("Cancelled request remained in flight")


def test_client_cancel_does_not_leak_or_kill_response_loop(
    ready_model: str, settings: TestSettings
) -> None:
    rng = np.random.default_rng(8001)
    query_ids = rng.choice(np.arange(100, 9000, dtype=np.int64), size=10, replace=False)
    item_embeds = (
        rng.standard_normal((settings.worker_crash_items, 1024), dtype=np.float32)
        * 0.02
    ).astype(np.float32)
    apply_softmax = np.asarray([True], dtype=np.bool_)

    query_input = grpcclient.InferInput("QUERY_IDS", query_ids.shape, "INT64")
    query_input.set_data_from_numpy(query_ids)
    item_input = grpcclient.InferInput("ITEM_EMBEDS", item_embeds.shape, "FP32")
    item_input.set_data_from_numpy(item_embeds)
    softmax_input = grpcclient.InferInput("APPLY_SOFTMAX", apply_softmax.shape, "BOOL")
    softmax_input.set_data_from_numpy(apply_softmax)

    completed: queue.Queue[object] = queue.Queue()

    def callback(result, error) -> None:
        completed.put(error if error is not None else result)

    with grpcclient.InferenceServerClient(url=settings.grpc_url) as client:
        request = client.async_infer(
            model_name=ready_model,
            inputs=[query_input, item_input, softmax_input],
            callback=callback,
        )
        wait_metric_at_least(
            settings.metrics_url,
            "sglang_backend_inflight_requests",
            1,
            settings.timeout,
        )
        request.cancel()
        result = completed.get(timeout=settings.timeout)
        assert isinstance(result, InferenceServerException)
        assert "cancel" in str(result).lower()

    # SGLang 0.5.14 async_score does not expose its internal request ID, so the
    # GPU work may finish instead of being scheduler-aborted. It must still be
    # released, and a failed send to the cancelled client must not terminate
    # the single response thread.
    wait_for_inflight_zero(settings)
    result = infer_once(settings.url, ready_model, settings.items, 8002)
    assert result["scores"].shape == (settings.items, SCORE_CLASSES)
