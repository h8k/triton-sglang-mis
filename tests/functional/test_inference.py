from __future__ import annotations

import numpy as np
import pytest

from common.config import TestSettings
from common.triton import build_inputs, expect_backend_error, infer
from rpc_transport.protocol import SCORE_CLASSES


pytestmark = [pytest.mark.integration, pytest.mark.gpu]


@pytest.mark.parametrize("items", [1, 3, 300])
def test_softmax_scores(ready_model: str, settings: TestSettings, items: int) -> None:
    result = infer(
        settings.url,
        ready_model,
        build_inputs(items, 1000 + items, apply_softmax=True),
    )
    scores = result["scores"]
    assert scores.shape == (items, SCORE_CLASSES)
    assert np.all(np.isfinite(scores))
    assert np.allclose(scores.sum(axis=1), 1.0, rtol=1e-4, atol=1e-5)
    assert result["prompt_tokens"].shape == (1,)
    assert int(result["prompt_tokens"][0]) > 0


def test_bf16_bits_softmax_scores(ready_model: str, settings: TestSettings) -> None:
    result = infer(
        settings.url,
        ready_model,
        build_inputs(
            300,
            1300,
            apply_softmax=True,
            embedding_format="bf16-bits",
        ),
    )
    scores = result["scores"]
    assert scores.shape == (300, SCORE_CLASSES)
    assert np.all(np.isfinite(scores))
    assert np.allclose(scores.sum(axis=1), 1.0, rtol=1e-4, atol=1e-5)


def test_bf16_bits_matches_fp32(ready_model: str, settings: TestSettings) -> None:
    fp32 = infer(
        settings.url,
        ready_model,
        build_inputs(300, 1301, embedding_format="fp32"),
    )["scores"]
    bf16 = infer(
        settings.url,
        ready_model,
        build_inputs(300, 1301, embedding_format="bf16-bits"),
    )["scores"]
    assert np.allclose(bf16, fp32, rtol=2e-3, atol=2e-4)


def test_optional_softmax_defaults_true(
    ready_model: str, settings: TestSettings
) -> None:
    result = infer(
        settings.url,
        ready_model,
        build_inputs(3, 2001, apply_softmax=None),
    )
    assert np.allclose(result["scores"].sum(axis=1), 1.0, rtol=1e-4, atol=1e-5)


def test_raw_logits(ready_model: str, settings: TestSettings) -> None:
    result = infer(
        settings.url,
        ready_model,
        build_inputs(3, 2002, apply_softmax=False),
    )
    assert result["scores"].shape == (3, SCORE_CLASSES)
    assert np.all(np.isfinite(result["scores"]))


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        (build_inputs(2, 3001, query_length=0), "QUERY_IDS must not be empty"),
        (
            build_inputs(2, 3002, embedding_width=512),
            "unexpected shape for input 'ITEM_EMBEDS'",
        ),
        (
            build_inputs(0, 3003),
            "ITEM_EMBEDS must contain at least one item",
        ),
        (
            build_inputs(2, 3004, nonfinite=True),
            "ITEM_EMBEDS contains NaN or infinity",
        ),
        (
            build_inputs(2, 3005, query_length=4097),
            "QUERY_IDS exceeds MAX_QUERY_TOKENS",
        ),
    ],
)
def test_invalid_inputs_return_400(
    triton_client,
    ready_model: str,
    inputs,
    message: str,
) -> None:
    error = expect_backend_error(triton_client, ready_model, inputs, message)
    assert "[400]" in error
    assert triton_client.is_model_ready(ready_model)


def test_item_count_limit_returns_400(triton_client, ready_model: str) -> None:
    inputs = build_inputs(8193, 3010)
    error = expect_backend_error(
        triton_client,
        ready_model,
        inputs,
        "ITEM_EMBEDS exceeds MAX_ITEMS_PER_REQUEST",
    )
    assert "[400]" in error
    assert triton_client.is_model_ready(ready_model)
