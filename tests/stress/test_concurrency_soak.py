from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from common.config import TestSettings
from common.observability import metric_value, segfault_count
from common.triton import infer_once
from rpc_transport.protocol import SCORE_CLASSES


pytestmark = [pytest.mark.integration, pytest.mark.gpu, pytest.mark.soak]


def test_concurrency_soak(
    triton_client, ready_model: str, settings: TestSettings
) -> None:
    if settings.soak_seconds <= 0:
        pytest.skip("requires --soak-seconds greater than zero")

    initial_segfaults = segfault_count(settings.server_log)
    deadline = time.monotonic() + settings.soak_seconds
    completed = 0

    with ThreadPoolExecutor(max_workers=settings.concurrency) as executor:
        while time.monotonic() < deadline:
            futures = [
                executor.submit(
                    infer_once,
                    settings.url,
                    ready_model,
                    settings.items,
                    100_000 + completed + index,
                )
                for index in range(settings.concurrency)
            ]
            for future in futures:
                result = future.result(timeout=settings.timeout)
                assert result["scores"].shape == (settings.items, SCORE_CLASSES)
                assert np.all(np.isfinite(result["scores"]))
                completed += 1

    assert completed >= settings.concurrency
    assert triton_client.is_server_live()
    assert triton_client.is_model_ready(ready_model)
    assert metric_value(settings.metrics_url, "sglang_backend_inflight_requests") == 0
    assert metric_value(settings.metrics_url, "sglang_backend_inflight_bytes") == 0
    assert segfault_count(settings.server_log) == initial_segfaults
