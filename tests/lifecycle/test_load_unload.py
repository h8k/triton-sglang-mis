from __future__ import annotations

import numpy as np
import pytest

from common.config import TestSettings
from common.observability import assert_gpu_workers_reaped, segfault_count
from common.triton import infer_once, load_model, unload_model
from rpc_transport.protocol import SCORE_CLASSES


pytestmark = [pytest.mark.integration, pytest.mark.gpu, pytest.mark.lifecycle]


def test_repeated_load_infer_unload(triton_client, settings: TestSettings) -> None:
    initial_segfaults = segfault_count(settings.server_log)
    unload_model(
        triton_client,
        settings.model,
        settings.timeout,
        settings.settle_seconds,
    )
    assert_gpu_workers_reaped(settings.triton_pid)

    for cycle in range(settings.cycles):
        load_model(triton_client, settings.model, settings.timeout)
        result = infer_once(settings.url, settings.model, settings.items, 5000 + cycle)
        assert result["scores"].shape == (settings.items, SCORE_CLASSES)
        assert np.all(np.isfinite(result["scores"]))
        unload_model(
            triton_client,
            settings.model,
            settings.timeout,
            settings.settle_seconds,
        )
        assert triton_client.is_server_live()
        assert_gpu_workers_reaped(settings.triton_pid)

    assert segfault_count(settings.server_log) == initial_segfaults
    load_model(triton_client, settings.model, settings.timeout)
