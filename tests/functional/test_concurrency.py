from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from common.config import TestSettings
from common.triton import infer_once
from rpc_transport.protocol import SCORE_CLASSES


pytestmark = [pytest.mark.integration, pytest.mark.gpu]


def test_concurrent_requests(ready_model: str, settings: TestSettings) -> None:
    with ThreadPoolExecutor(max_workers=settings.concurrency) as executor:
        futures = [
            executor.submit(
                infer_once,
                settings.url,
                ready_model,
                settings.items,
                10000 + index,
            )
            for index in range(settings.concurrency)
        ]
        results = [future.result(timeout=settings.timeout) for future in futures]

    for result in results:
        assert result["scores"].shape == (settings.items, SCORE_CLASSES)
        assert np.all(np.isfinite(result["scores"]))
