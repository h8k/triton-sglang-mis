from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, median

import numpy as np
import tritonclient.http as httpclient

from rpc_transport.http_client import TRITON_RPC_TIMING_NAMES
from rpc_transport.protocol import SCORE_CLASSES


_CLIENTS = threading.local()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="localhost:18000")
    parser.add_argument("--model", default="sglang_mis")
    parser.add_argument("--items", type=int, default=300)
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--embedding-format",
        choices=("fp32", "bf16-bits"),
        default="fp32",
        help="Wire format for item embeddings; bf16-bits uses UINT16 BF16 payloads.",
    )
    parser.add_argument(
        "--request-rpc-timings",
        action="store_true",
        help="Request and summarize the RPC_TIMINGS_NS diagnostic output.",
    )
    return parser.parse_args()


def get_client(url: str) -> httpclient.InferenceServerClient:
    client = getattr(_CLIENTS, "client", None)
    if client is None:
        client = httpclient.InferenceServerClient(url=url, concurrency=1)
        _CLIENTS.client = client
    return client


def fp32_to_bf16_bits(values: np.ndarray) -> np.ndarray:
    """Round FP32 to BF16 and return the raw 16-bit representation."""
    values = np.ascontiguousarray(values, dtype=np.float32)
    bits = values.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))
    return ((bits + rounding_bias) >> 16).astype(np.uint16)


def prepare_arrays(
    args: argparse.Namespace, request_index: int
) -> list[tuple[str, np.ndarray, str]]:
    rng = np.random.default_rng(args.seed + request_index)
    query_ids = rng.choice(np.arange(100, 9000, dtype=np.int64), size=10, replace=False)
    item_embeds = (
        rng.standard_normal((args.items, 1024), dtype=np.float32) * 0.02
    ).astype(np.float32)
    apply_softmax = np.asarray([True], dtype=np.bool_)

    if args.embedding_format == "bf16-bits":
        item_payload = fp32_to_bf16_bits(item_embeds)
        item_name = "ITEM_EMBEDS_BF16_BITS"
        item_datatype = "UINT16"
    else:
        item_payload = item_embeds
        item_name = "ITEM_EMBEDS"
        item_datatype = "FP32"
    return [
        ("QUERY_IDS", query_ids, "INT64"),
        (item_name, item_payload, item_datatype),
        ("APPLY_SOFTMAX", apply_softmax, "BOOL"),
    ]


def build_inputs(
    arrays: list[tuple[str, np.ndarray, str]],
) -> list[httpclient.InferInput]:
    inputs = []
    for name, array, datatype in arrays:
        value = httpclient.InferInput(name, array.shape, datatype)
        value.set_data_from_numpy(array, binary_data=True)
        inputs.append(value)
    return inputs


def infer_once(
    args: argparse.Namespace,
    request_index: int,
    inputs: list[httpclient.InferInput],
) -> dict:
    started = time.perf_counter()
    requested_outputs = [
        httpclient.InferRequestedOutput("SCORES", binary_data=True),
        httpclient.InferRequestedOutput("PROMPT_TOKENS", binary_data=True),
    ]
    if args.request_rpc_timings:
        requested_outputs.append(
            httpclient.InferRequestedOutput("RPC_TIMINGS_NS", binary_data=True)
        )
    result = get_client(args.url).infer(
        model_name=args.model,
        inputs=inputs,
        outputs=requested_outputs,
        request_id=str(request_index),
    )
    latency = time.perf_counter() - started
    scores = result.as_numpy("SCORES")
    prompt_tokens = result.as_numpy("PROMPT_TOKENS")
    if scores.shape != (args.items, SCORE_CLASSES):
        raise RuntimeError(f"Unexpected SCORES shape: {scores.shape}")
    response = {
        "latency_seconds": latency,
        "scores_shape": list(scores.shape),
        "score_sum": float(scores.sum()),
        "prompt_tokens": int(prompt_tokens[0]),
    }
    if args.request_rpc_timings:
        timing_values = result.as_numpy("RPC_TIMINGS_NS").reshape(-1)
        if timing_values.size != len(TRITON_RPC_TIMING_NAMES):
            raise RuntimeError(
                "Unexpected RPC_TIMINGS_NS size: "
                f"{timing_values.size}, expected {len(TRITON_RPC_TIMING_NAMES)}"
            )
        response["rpc_timings"] = {
            name: int(value)
            for name, value in zip(TRITON_RPC_TIMING_NAMES, timing_values, strict=True)
        }
    return response


def percentile(values: list[float], percentile_value: float) -> float:
    return float(np.percentile(np.asarray(values), percentile_value))


def main() -> None:
    args = parse_args()
    preparation_started = time.perf_counter()
    indexed_arrays = [
        (index, prepare_arrays(args, index))
        for index in range(-args.warmups, args.requests)
    ]
    prepared_requests = [
        (index, build_inputs(arrays)) for index, arrays in indexed_arrays
    ]
    warmup_requests = prepared_requests[: args.warmups]
    measured_requests = prepared_requests[args.warmups :]
    input_preparation_seconds = time.perf_counter() - preparation_started

    for request_index, inputs in warmup_requests:
        infer_once(args, request_index, inputs)

    wall_started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        results = list(
            executor.map(
                lambda prepared: infer_once(args, prepared[0], prepared[1]),
                measured_requests,
            )
        )
    wall_seconds = time.perf_counter() - wall_started

    latencies = [result["latency_seconds"] for result in results]
    summary = {
        "items": args.items,
        "requests": args.requests,
        "concurrency": args.concurrency,
        "embedding_format": args.embedding_format,
        "embedding_bytes_per_request": args.items
        * 1024
        * (2 if args.embedding_format == "bf16-bits" else 4),
        "input_preparation_seconds": input_preparation_seconds,
        "mean_ms": mean(latencies) * 1000,
        "p50_ms": median(latencies) * 1000,
        "p95_ms": percentile(latencies, 95) * 1000,
        "p99_ms": percentile(latencies, 99) * 1000,
        "wall_seconds": wall_seconds,
        "requests_per_second": args.requests / wall_seconds,
        "items_per_second": args.requests * args.items / wall_seconds,
        "serial_items_per_second": args.requests * args.items / sum(latencies),
        "first_result": results[0],
    }
    if args.request_rpc_timings:
        timing_summary = {}
        for name in TRITON_RPC_TIMING_NAMES:
            if name == "rpc_attempts":
                continue
            values_ms = [result["rpc_timings"][name] / 1_000_000 for result in results]
            timing_summary[name.removesuffix("_ns") + "_ms"] = {
                "mean": mean(values_ms),
                "p50": median(values_ms),
                "p95": percentile(values_ms, 95),
                "p99": percentile(values_ms, 99),
            }
        summary["rpc_timing_ms"] = timing_summary
        summary["rpc_attempts_max"] = max(
            result["rpc_timings"]["rpc_attempts"] for result in results
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
