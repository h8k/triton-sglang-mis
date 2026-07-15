from __future__ import annotations

import asyncio
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ADAPTER_PATH = PROJECT_ROOT / "model_repository" / "sglang_mis" / "1" / "adapter.py"


def load_adapter_module():
    spec = importlib.util.spec_from_file_location("qwen3_mis_adapter", ADAPTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AdapterParameters:
    """Minimal test double for the public backend parameter-reader contract."""

    def __init__(self, parameters: dict[str, str]) -> None:
        self._parameters = parameters

    def get_int(self, name: str, default: int, *, minimum: int | None = None) -> int:
        value = int(self._parameters.get(name, default))
        if minimum is not None and value < minimum:
            raise ValueError(f"{name} must be greater than or equal to {minimum}")
        return value

    def get_bool(self, name: str, default: bool) -> bool:
        raw_value = self._parameters.get(name)
        if raw_value is None:
            return default
        normalized = raw_value.strip().lower()
        if normalized in {"true", "yes", "1"}:
            return True
        if normalized in {"false", "no", "0"}:
            return False
        raise ValueError(f"{name} must be a boolean value")


def context(**parameters: str) -> dict:
    model_config = {
        "parameters": {
            name: {"string_value": value} for name, value in parameters.items()
        }
    }
    return {
        "model_config": model_config,
        "engine_config": {"enable_mis": True},
        "model_dir": str(ADAPTER_PATH.parent),
        "parameters": AdapterParameters(parameters),
    }


def test_mis_engine_configuration_is_required() -> None:
    module = load_adapter_module()
    with pytest.raises(ValueError, match="enable_mis"):
        module.validate_engine_config({"enable_mis": False}, context())


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        (
            {
                "QUERY_IDS": np.empty((0,), dtype=np.int64),
                "ITEM_EMBEDS": np.zeros((1, 1024), dtype=np.float32),
            },
            "QUERY_IDS must not be empty",
        ),
        (
            {
                "QUERY_IDS": np.asarray([1], dtype=np.int64),
                "ITEM_EMBEDS": np.zeros((0, 1024), dtype=np.float32),
            },
            "at least one item",
        ),
        (
            {
                "QUERY_IDS": np.asarray([1], dtype=np.int64),
                "ITEM_EMBEDS": np.full((1, 1024), np.nan, dtype=np.float32),
            },
            "NaN or infinity",
        ),
        (
            {
                "QUERY_IDS": np.asarray([1], dtype=np.int64),
                "ITEM_EMBEDS_BF16_BITS": np.full((1, 1024), 0x7F80, dtype=np.uint16),
            },
            "NaN or infinity",
        ),
        (
            {
                "QUERY_IDS": np.asarray([1], dtype=np.int64),
                "ITEM_EMBEDS": np.zeros((1, 1024), dtype=np.float32),
                "ITEM_EMBEDS_BF16_BITS": np.zeros((1, 1024), dtype=np.uint16),
            },
            "exactly one",
        ),
        (
            {"QUERY_IDS": np.asarray([1], dtype=np.int64)},
            "exactly one",
        ),
    ],
)
def test_invalid_inputs_are_rejected_before_torch_import(inputs, message) -> None:
    module = load_adapter_module()
    adapter = module.SGLangAdapter(types.SimpleNamespace(), context())
    with pytest.raises(ValueError, match=message):
        asyncio.run(adapter.execute(inputs))


@pytest.mark.parametrize("embedding_format", ["fp32", "bf16-bits"])
def test_adapter_maps_inputs_to_async_score(monkeypatch, embedding_format) -> None:
    module = load_adapter_module()

    class FakeEmbeddings:
        def __init__(self, array):
            self.array = array
            self.shape = array.shape

        def __getitem__(self, index):
            return self.array[index]

        def view(self, dtype):
            self.view_dtype = dtype
            return self

        def unbind(self, dimension):
            assert dimension == 0
            return [self.array[index] for index in range(self.shape[0])]

    fake_bfloat16 = object()
    fake_torch = types.SimpleNamespace(bfloat16=fake_bfloat16)

    def fake_from_numpy(array):
        fake_torch.last_embeddings = FakeEmbeddings(array)
        return fake_torch.last_embeddings

    fake_torch.from_numpy = fake_from_numpy
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class FakeEngine:
        async def async_score(self, **kwargs):
            self.kwargs = kwargs
            count = len(kwargs["items"])
            return types.SimpleNamespace(
                scores=np.full((count, 3), 0.5, dtype=np.float32),
                prompt_tokens=17,
            )

    engine = FakeEngine()
    adapter = module.SGLangAdapter(engine, context())
    if embedding_format == "bf16-bits":
        embedding_input = {
            "ITEM_EMBEDS_BF16_BITS": np.zeros((3, 1024), dtype=np.uint16)
        }
    else:
        embedding_input = {"ITEM_EMBEDS": np.zeros((3, 1024), dtype=np.float32)}
    outputs = asyncio.run(
        adapter.execute(
            {
                "QUERY_IDS": np.asarray([10, 11], dtype=np.int64),
                **embedding_input,
            }
        )
    )
    assert outputs["SCORES"].shape == (3, 3)
    assert outputs["PROMPT_TOKENS"].tolist() == [17]
    assert engine.kwargs["query"] == [10, 11]
    assert engine.kwargs["apply_softmax"] is True
    if embedding_format == "bf16-bits":
        assert fake_torch.last_embeddings.view_dtype is fake_bfloat16
