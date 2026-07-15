from __future__ import annotations

import numpy as np
import pytest
import tritonclient.http as httpclient

from common.config import TestSettings
from common.repository import temporary_diagnostic_model
from common.triton import load_model, unload_model


pytestmark = [pytest.mark.integration, pytest.mark.gpu, pytest.mark.lifecycle]


def test_sglang_unload_does_not_affect_python_model(
    triton_client, ready_model: str, settings: TestSettings
) -> None:
    diagnostic_model = "python_noop"
    with temporary_diagnostic_model(settings.model_repository, diagnostic_model):
        load_model(triton_client, diagnostic_model, settings.timeout)

        value = np.asarray([17], dtype=np.int32)
        input_tensor = httpclient.InferInput("INPUT", value.shape, "INT32")
        input_tensor.set_data_from_numpy(value, binary_data=True)
        first = triton_client.infer(diagnostic_model, [input_tensor])
        np.testing.assert_array_equal(first.as_numpy("OUTPUT"), value)

        unload_model(
            triton_client,
            ready_model,
            settings.timeout,
            settings.settle_seconds,
        )
        second = triton_client.infer(diagnostic_model, [input_tensor])
        np.testing.assert_array_equal(second.as_numpy("OUTPUT"), value)
        assert triton_client.is_server_live()

        unload_model(triton_client, diagnostic_model, settings.timeout)
        load_model(triton_client, ready_model, settings.timeout)
