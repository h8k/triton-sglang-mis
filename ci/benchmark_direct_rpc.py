from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, median

import numpy as np

from rpc_transport.http_client import MISRPCClient, RPC_TIMING_NAMES
from rpc_transport.protocol import SCORE_CLASSES


_CLIENTS = threading.local()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://localhost:19000")
    parser.add_argument("--items", type=int, default=300)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    return parser.parse_args()


def get_client(args: argparse.Namespace) -> MISRPCClient:
    client = getattr(_CLIENTS, "client", None)
    if client is None:
        client = MISRPCClient(args.endpoint, args.timeout_seconds)
        _CLIENTS.client = client
    return client


def fp32_to_bf16_bits(values: np.ndarray) -> np.ndarray:
    values = np.ascontiguousarray(values, dtype=np.float32)
    bits = values.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))
    return ((bits + rounding_bias) >> 16).astype(np.uint16)


def prepare_request(
    args: argparse.Namespace, request_index: int
) -> tuple[int, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(args.seed + request_index)
    query_ids = rng.choice(np.arange(100, 9000, dtype=np.int64), size=10, replace=False)
    item_embeds = (
        rng.standard_normal((args.items, 1024), dtype=np.float32) * 0.02
    ).astype(np.float32)
    return request_index, query_ids, fp32_to_bf16_bits(item_embeds)


def percentile(values: list[float], percentile_value: float) -> float:
    return float(np.percentile(np.asarray(values), percentile_value))


def infer_once(
    args: argparse.Namespace,
    prepared: tuple[int, np.ndarray, np.ndarray],
) -> dict[str, object]:
    request_index, query_ids, embeddings = prepared
    del request_index
    started = time.perf_counter()
    outputs, timings = get_client(args).score_with_timings(query_ids, embeddings, True)
    latency = time.perf_counter() - started
    scores = outputs["SCORES"]
    if scores.shape != (args.items, SCORE_CLASSES):
        raise RuntimeError(f"Unexpected SCORES shape: {scores.shape}")
    return {
        "latency_seconds": latency,
        "scores_shape": list(scores.shape),
        "score_sum": float(scores.sum()),
        "prompt_tokens": int(outputs["PROMPT_TOKENS"][0]),
        "rpc_timings": {
            name: int(value)
            for name, value in zip(RPC_TIMING_NAMES, timings.as_array(), strict=True)
        },
    }


def main() -> None:
    args = parse_args()
    preparation_started = time.perf_counter()
    prepared_requests = [
        prepare_request(args, index) for index in range(-args.warmups, args.requests)
    ]
    warmups = prepared_requests[: args.warmups]
    measured = prepared_requests[args.warmups :]
    input_preparation_seconds = time.perf_counter() - preparation_started

    for prepared in warmups:
        infer_once(args, prepared)

    wall_started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        results = list(
            executor.map(lambda request: infer_once(args, request), measured)
        )
    wall_seconds = time.perf_counter() - wall_started

    latencies_ms = [float(result["latency_seconds"]) * 1000 for result in results]
    timing_summary = {}
    for name in RPC_TIMING_NAMES:
        if name == "rpc_attempts":
            continue
        values_ms = [int(result["rpc_timings"][name]) / 1_000_000 for result in results]
        timing_summary[name.removesuffix("_ns") + "_ms"] = {
            "mean": mean(values_ms),
            "p50": median(values_ms),
            "p95": percentile(values_ms, 95),
            "p99": percentile(values_ms, 99),
        }

    summary = {
        "path": "direct-binary-rpc",
        "items": args.items,
        "requests": args.requests,
        "concurrency": args.concurrency,
        "embedding_format": "bf16-bits",
        "embedding_bytes_per_request": args.items * 1024 * 2,
        "input_preparation_seconds": input_preparation_seconds,
        "mean_ms": mean(latencies_ms),
        "p50_ms": median(latencies_ms),
        "p95_ms": percentile(latencies_ms, 95),
        "p99_ms": percentile(latencies_ms, 99),
        "wall_seconds": wall_seconds,
        "requests_per_second": args.requests / wall_seconds,
        "items_per_second": args.requests * args.items / wall_seconds,
        "rpc_timing_ms": timing_summary,
        "rpc_attempts_max": max(
            int(result["rpc_timings"]["rpc_attempts"]) for result in results
        ),
        "first_result": results[0],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
