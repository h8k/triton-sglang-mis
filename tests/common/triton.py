from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
import tritonclient.http as httpclient
from tritonclient.utils import InferenceServerException


_CLIENTS = threading.local()


def fp32_to_bf16_bits(values: np.ndarray) -> np.ndarray:
    """Round FP32 values to the raw BF16 representation without a Python loop."""
    values = np.ascontiguousarray(values, dtype=np.float32)
    bits = values.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))
    return ((bits + rounding_bias) >> 16).astype(np.uint16)


def client_for_thread(url: str) -> httpclient.InferenceServerClient:
    client = getattr(_CLIENTS, "client", None)
    if client is None:
        client = httpclient.InferenceServerClient(url=url, concurrency=1)
        _CLIENTS.client = client
    return client


def wait_model(
    client: httpclient.InferenceServerClient,
    model: str,
    ready: bool,
    timeout: float,
) -> None:
    deadline = time.monotonic() + timeout
    while client.is_model_ready(model) != ready:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for {model} ready={ready}")
        time.sleep(0.1)


def load_model(
    client: httpclient.InferenceServerClient, model: str, timeout: float
) -> None:
    if client.is_model_ready(model):
        return
    client.load_model(model)
    wait_model(client, model, True, timeout)


def unload_model(
    client: httpclient.InferenceServerClient,
    model: str,
    timeout: float,
    settle_seconds: float = 0,
) -> None:
    if client.is_model_ready(model):
        client.unload_model(model)
        wait_model(client, model, False, timeout)
    if settle_seconds:
        time.sleep(settle_seconds)


def build_inputs(
    items: int,
    seed: int,
    *,
    query_length: int = 10,
    embedding_width: int = 1024,
    apply_softmax: bool | None = True,
    nonfinite: bool = False,
    embedding_format: str = "fp32",
) -> list[httpclient.InferInput]:
    rng = np.random.default_rng(seed)
    query_ids = rng.choice(
        np.arange(100, 9000, dtype=np.int64),
        size=query_length,
        replace=False,
    )
    item_embeds = (
        rng.standard_normal((items, embedding_width), dtype=np.float32) * 0.02
    ).astype(np.float32)
    if nonfinite and item_embeds.size:
        item_embeds.reshape(-1)[0] = np.nan

    query_input = httpclient.InferInput("QUERY_IDS", query_ids.shape, "INT64")
    query_input.set_data_from_numpy(query_ids, binary_data=True)
    if embedding_format == "bf16-bits":
        item_payload = fp32_to_bf16_bits(item_embeds)
        item_input = httpclient.InferInput(
            "ITEM_EMBEDS_BF16_BITS", item_payload.shape, "UINT16"
        )
    elif embedding_format == "fp32":
        item_payload = item_embeds
        item_input = httpclient.InferInput("ITEM_EMBEDS", item_payload.shape, "FP32")
    else:
        raise ValueError(f"unsupported embedding format: {embedding_format}")
    item_input.set_data_from_numpy(item_payload, binary_data=True)
    inputs = [query_input, item_input]
    if apply_softmax is not None:
        value = np.asarray([apply_softmax], dtype=np.bool_)
        softmax_input = httpclient.InferInput("APPLY_SOFTMAX", value.shape, "BOOL")
        softmax_input.set_data_from_numpy(value, binary_data=True)
        inputs.append(softmax_input)
    return inputs


def build_inputs_from_arrays(
    query_ids: np.ndarray,
    item_embeds: np.ndarray,
    apply_softmax: bool,
) -> list[httpclient.InferInput]:
    query_ids = np.asarray(query_ids, dtype=np.int64)
    item_embeds = np.asarray(item_embeds, dtype=np.float32)
    softmax = np.asarray([apply_softmax], dtype=np.bool_)
    query_input = httpclient.InferInput("QUERY_IDS", query_ids.shape, "INT64")
    query_input.set_data_from_numpy(query_ids, binary_data=True)
    item_input = httpclient.InferInput("ITEM_EMBEDS", item_embeds.shape, "FP32")
    item_input.set_data_from_numpy(item_embeds, binary_data=True)
    softmax_input = httpclient.InferInput("APPLY_SOFTMAX", softmax.shape, "BOOL")
    softmax_input.set_data_from_numpy(softmax, binary_data=True)
    return [query_input, item_input, softmax_input]


def infer(
    url: str,
    model: str,
    inputs: list[httpclient.InferInput],
) -> dict[str, Any]:
    started = time.perf_counter()
    result = client_for_thread(url).infer(
        model_name=model,
        inputs=inputs,
        outputs=[
            httpclient.InferRequestedOutput("SCORES", binary_data=True),
            httpclient.InferRequestedOutput("PROMPT_TOKENS", binary_data=True),
        ],
    )
    return {
        "scores": result.as_numpy("SCORES"),
        "prompt_tokens": result.as_numpy("PROMPT_TOKENS"),
        "latency_ms": (time.perf_counter() - started) * 1000,
    }


def infer_once(url: str, model: str, items: int, seed: int) -> dict[str, Any]:
    return infer(url, model, build_inputs(items, seed))


def expect_backend_error(
    client: httpclient.InferenceServerClient,
    model: str,
    inputs: list[httpclient.InferInput],
    expected: str,
) -> str:
    try:
        client.infer(model_name=model, inputs=inputs)
    except InferenceServerException as error:
        message = str(error)
        if expected.lower() not in message.lower():
            raise AssertionError(
                f"Expected error containing {expected!r}, got {message!r}"
            ) from error
        return message
    raise AssertionError(f"Expected inference to fail with {expected!r}")


def repository_entry(
    client: httpclient.InferenceServerClient, model: str
) -> dict[str, Any] | None:
    entries = client.get_model_repository_index()
    for entry in entries:
        if entry.get("name") == model:
            return entry
    return None
