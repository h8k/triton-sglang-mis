from __future__ import annotations

import pytest
from tritonclient.utils import InferenceServerException

from common.config import TestSettings
from common.observability import log_contains, segfault_count
from common.repository import temporary_diagnostic_model
from common.triton import repository_entry, unload_model


pytestmark = [
    pytest.mark.integration,
    pytest.mark.gpu,
    pytest.mark.fault,
]


@pytest.mark.parametrize(
    ("invalid_model", "expected_log"),
    [
        ("sglang_invalid_config", "model.json must contain a non-empty model_path"),
        (
            "sglang_invalid_version",
            "Triton expected 0.0.0, got 2.69.0",
        ),
        ("sglang_invalid", "not_a_real_sglang_argument"),
    ],
)
def test_invalid_model_is_isolated(
    triton_client,
    ready_model: str,
    settings: TestSettings,
    invalid_model: str,
    expected_log: str,
) -> None:
    initial_segfaults = segfault_count(settings.server_log)
    with temporary_diagnostic_model(settings.model_repository, invalid_model):
        try:
            with pytest.raises(InferenceServerException):
                triton_client.load_model(invalid_model)
            entry = repository_entry(triton_client, invalid_model)
            assert entry is not None
            assert entry["state"] == "UNAVAILABLE"
            assert triton_client.is_model_ready(ready_model)
            assert triton_client.is_server_live()
            if settings.server_log is not None:
                assert log_contains(settings.server_log, expected_log)
            assert segfault_count(settings.server_log) == initial_segfaults
        finally:
            try:
                triton_client.unload_model(invalid_model)
            except InferenceServerException:
                pass
            unload_model(triton_client, invalid_model, settings.timeout)
