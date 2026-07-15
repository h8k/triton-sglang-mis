from __future__ import annotations

import pytest

from common.config import TestSettings
from common.observability import metric_value, wait_metric_at_least
from common.triton import infer_once


pytestmark = [pytest.mark.integration, pytest.mark.gpu]


def test_request_metrics_accounting(ready_model: str, settings: TestSettings) -> None:
    accepted_name = "sglang_backend_requests_total"
    completed_name = "sglang_backend_requests_completed_total"
    accepted_before = metric_value(settings.metrics_url, accepted_name) or 0
    completed_before = metric_value(settings.metrics_url, completed_name) or 0

    infer_once(settings.url, ready_model, settings.items, 4001)

    wait_metric_at_least(
        settings.metrics_url, accepted_name, accepted_before + 1, settings.timeout
    )
    wait_metric_at_least(
        settings.metrics_url, completed_name, completed_before + 1, settings.timeout
    )
    assert metric_value(settings.metrics_url, "sglang_backend_inflight_requests") == 0
    assert metric_value(settings.metrics_url, "sglang_backend_inflight_bytes") == 0


def test_metric_families_are_registered(
    ready_model: str, settings: TestSettings
) -> None:
    del ready_model
    names = [
        "sglang_backend_inflight_requests",
        "sglang_backend_inflight_bytes",
        "sglang_backend_requests_total",
        "sglang_backend_requests_completed_total",
        "sglang_backend_requests_failed_total",
        "sglang_backend_requests_rejected_total",
    ]
    for name in names:
        assert metric_value(settings.metrics_url, name) is not None
