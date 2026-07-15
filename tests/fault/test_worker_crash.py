from __future__ import annotations

import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from tritonclient.utils import InferenceServerException

from common.config import TestSettings
from common.observability import (
    assert_gpu_workers_reaped,
    metric_value,
    scheduler_pid,
    segfault_count,
    wait_metric_absent,
    wait_metric_at_least,
)
from common.triton import (
    build_inputs,
    client_for_thread,
    load_model,
    wait_model,
)


pytestmark = [
    pytest.mark.integration,
    pytest.mark.gpu,
    pytest.mark.fault,
]


def test_idle_scheduler_crash_unloads_model(
    triton_client, ready_model: str, settings: TestSettings
) -> None:
    initial_segfaults = segfault_count(settings.server_log)
    killed_pid = scheduler_pid()
    subprocess.run(["kill", "-KILL", str(killed_pid)], check=True)

    wait_model(triton_client, ready_model, False, settings.timeout)
    wait_metric_absent(
        settings.metrics_url,
        "sglang_backend_inflight_requests",
        settings.timeout,
    )
    time.sleep(settings.settle_seconds)
    assert triton_client.is_server_live()
    assert_gpu_workers_reaped(settings.triton_pid)
    assert segfault_count(settings.server_log) == initial_segfaults
    load_model(triton_client, ready_model, settings.timeout)


def test_scheduler_crash_fails_request_and_unloads_model(
    triton_client, ready_model: str, settings: TestSettings
) -> None:
    initial_segfaults = segfault_count(settings.server_log)
    inputs = build_inputs(settings.worker_crash_items, 7001)

    def request() -> None:
        client_for_thread(settings.url).infer(model_name=ready_model, inputs=inputs)

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(request)
        wait_metric_at_least(
            settings.metrics_url,
            "sglang_backend_inflight_requests",
            1,
            settings.timeout,
        )
        killed_pid = scheduler_pid()
        subprocess.run(["kill", "-KILL", str(killed_pid)], check=True)
        with pytest.raises(InferenceServerException) as error:
            future.result(timeout=settings.timeout)
        assert "SGLang worker process failed" in str(error.value)
        assert "[503]" in str(error.value)

    wait_model(triton_client, ready_model, False, settings.timeout)
    wait_metric_absent(
        settings.metrics_url,
        "sglang_backend_inflight_requests",
        settings.timeout,
    )
    time.sleep(settings.settle_seconds)
    assert time.monotonic() - started < settings.timeout
    assert triton_client.is_server_live()
    assert metric_value(settings.metrics_url, "sglang_backend_inflight_bytes") is None
    assert_gpu_workers_reaped(settings.triton_pid)
    assert segfault_count(settings.server_log) == initial_segfaults
    load_model(triton_client, ready_model, settings.timeout)
