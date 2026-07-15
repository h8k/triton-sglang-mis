from __future__ import annotations

import numpy as np
import pytest

from common.config import TestSettings
from common.triton import build_inputs_from_arrays, infer


pytestmark = [pytest.mark.integration, pytest.mark.gpu, pytest.mark.accuracy]


def test_checkpoint_golden_scores(ready_model: str, settings: TestSettings) -> None:
    if settings.golden_file is None:
        pytest.skip("requires --golden-file from the target checkpoint")
    data = np.load(settings.golden_file)
    result = infer(
        settings.url,
        ready_model,
        build_inputs_from_arrays(
            data["query_ids"],
            data["item_embeds"],
            bool(data["apply_softmax"].reshape(-1)[0]),
        ),
    )
    np.testing.assert_allclose(
        result["scores"],
        data["scores"],
        rtol=settings.score_rtol,
        atol=settings.score_atol,
    )
