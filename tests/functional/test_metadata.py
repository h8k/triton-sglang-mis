from __future__ import annotations

import pytest

from common.config import TestSettings
from common.triton import repository_entry


pytestmark = [pytest.mark.integration, pytest.mark.gpu]


def test_model_config_contract(
    triton_client, ready_model: str, settings: TestSettings
) -> None:
    config = triton_client.get_model_config(ready_model)
    assert config["backend"] == "sglang"
    assert config["max_batch_size"] == 0
    assert {value["name"] for value in config["input"]} == {
        "QUERY_IDS",
        "ITEM_EMBEDS",
        "ITEM_EMBEDS_BF16_BITS",
        "APPLY_SOFTMAX",
    }
    assert {value["name"] for value in config["output"]} == {
        "SCORES",
        "PROMPT_TOKENS",
    }


def test_model_metadata_and_repository_state(triton_client, ready_model: str) -> None:
    metadata = triton_client.get_model_metadata(ready_model)
    assert metadata["name"] == ready_model
    assert metadata["versions"] == ["1"]
    entry = repository_entry(triton_client, ready_model)
    assert entry is not None
    assert entry["state"] == "READY"
