from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from tritonclient.utils import InferenceServerException

from common.config import TestSettings
from common.observability import (
    assert_gpu_workers_reaped,
    metric_value,
    wait_metric_at_least,
)
from common.triton import build_inputs, client_for_thread, load_model, unload_model


pytestmark = [pytest.mark.integration, pytest.mark.gpu, pytest.mark.lifecycle]


def test_unload_drains_admitted_requests(
    triton_client, ready_model: str, settings: TestSettings
) -> None:
    barrier = threading.Barrier(settings.concurrency + 1)

    def request(index: int) -> str:
        barrier.wait(timeout=settings.timeout)
        try:
            client_for_thread(settings.url).infer(
                model_name=ready_model,
                inputs=build_inputs(settings.inflight_items, 6000 + index),
            )
            return "completed"
        except InferenceServerException as error:
            assert "[404]" in str(error) or "[503]" in str(error)
            return "rejected"

    with ThreadPoolExecutor(max_workers=settings.concurrency) as executor:
        futures = [
            executor.submit(request, index) for index in range(settings.concurrency)
        ]
        barrier.wait(timeout=settings.timeout)
        observed = wait_metric_at_least(
            settings.metrics_url,
            "sglang_backend_inflight_requests",
            1,
            settings.timeout,
        )
        unload_model(
            triton_client,
            ready_model,
            settings.timeout,
            settings.settle_seconds,
        )
        results = [future.result(timeout=settings.timeout) for future in futures]

    assert results.count("completed") >= int(observed)
    assert (
        metric_value(settings.metrics_url, "sglang_backend_inflight_requests") is None
    )
    assert_gpu_workers_reaped(settings.triton_pid)
    load_model(triton_client, ready_model, settings.timeout)
