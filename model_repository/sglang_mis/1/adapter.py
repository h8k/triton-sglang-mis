from __future__ import annotations

from typing import Any

import numpy as np


_PLACEHOLDER_TOKEN_ID = 50
_SCORE_CLASSES = 3


def validate_engine_config(
    engine_config: dict[str, Any], context: dict[str, Any]
) -> None:
    del context
    if engine_config.get("enable_mis") is not True:
        raise ValueError("model.json must set enable_mis to true")


class SGLangAdapter:
    """Qwen3 multi-item scoring contract for the generic SGLang backend."""

    def __init__(self, engine: Any, context: dict[str, Any]) -> None:
        self._engine = engine
        parameters = context["parameters"]
        self._max_items = parameters.get_int("MAX_ITEMS_PER_REQUEST", 8192, minimum=1)
        self._max_query_tokens = parameters.get_int("MAX_QUERY_TOKENS", 4096, minimum=1)
        self._validate_finite_embeddings = parameters.get_bool(
            "VALIDATE_FINITE_EMBEDDINGS", True
        )
        self._items_cache: dict[int, list[list[int]]] = {}

    async def execute(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        query_ids = np.asarray(inputs["QUERY_IDS"], dtype=np.int64).reshape(-1)
        has_fp32 = "ITEM_EMBEDS" in inputs
        has_bf16_bits = "ITEM_EMBEDS_BF16_BITS" in inputs
        if has_fp32 == has_bf16_bits:
            raise ValueError(
                "exactly one of ITEM_EMBEDS or ITEM_EMBEDS_BF16_BITS must be provided"
            )

        if has_bf16_bits:
            embedding_name = "ITEM_EMBEDS_BF16_BITS"
            item_values = np.asarray(inputs[embedding_name], dtype=np.uint16)
        else:
            embedding_name = "ITEM_EMBEDS"
            item_values = np.asarray(inputs[embedding_name], dtype=np.float32)

        if query_ids.size == 0:
            raise ValueError("QUERY_IDS must not be empty")
        if query_ids.size > self._max_query_tokens:
            raise ValueError(
                f"QUERY_IDS exceeds MAX_QUERY_TOKENS={self._max_query_tokens}"
            )
        if item_values.shape[0] == 0:
            raise ValueError(f"{embedding_name} must contain at least one item")
        if item_values.shape[0] > self._max_items:
            raise ValueError(
                f"{embedding_name} exceeds MAX_ITEMS_PER_REQUEST={self._max_items}"
            )
        if self._validate_finite_embeddings:
            if has_bf16_bits:
                exponent = item_values & np.uint16(0x7F80)
                all_finite = bool(np.all(exponent != np.uint16(0x7F80)))
            else:
                all_finite = bool(np.isfinite(item_values).all())
            if not all_finite:
                raise ValueError(f"{embedding_name} contains NaN or infinity")

        apply_softmax_values = inputs.get("APPLY_SOFTMAX")
        if apply_softmax_values is None:
            apply_softmax = True
        else:
            apply_softmax = bool(np.asarray(apply_softmax_values).item())

        import torch

        embeddings = torch.from_numpy(item_values)
        if has_bf16_bits:
            embeddings = embeddings.view(torch.bfloat16)
        num_items = embeddings.shape[0]
        items = self._items_cache.get(num_items)
        if items is None:
            items = [[_PLACEHOLDER_TOKEN_ID] for _ in range(num_items)]
            self._items_cache[num_items] = items
        item_embed_overrides = [[row] for row in embeddings.unbind(0)]
        result = await self._engine.async_score(
            query=query_ids.tolist(),
            items=items,
            embed_override_token_id=_PLACEHOLDER_TOKEN_ID,
            item_embed_overrides=item_embed_overrides,
            apply_softmax=apply_softmax,
        )

        scores = np.asarray(result.scores, dtype=np.float32)
        if scores.ndim != 2 or scores.shape[1] != _SCORE_CLASSES:
            raise RuntimeError(f"unexpected SCORES shape {scores.shape}")
        if not np.isfinite(scores).all():
            raise RuntimeError("SGLang returned non-finite scores")
        return {
            "SCORES": scores,
            "PROMPT_TOKENS": np.asarray([result.prompt_tokens], dtype=np.int64),
        }
