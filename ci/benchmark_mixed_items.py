from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, median
from typing import TYPE_CHECKING

import numpy as np

from rpc_transport.http_client import TRITON_RPC_TIMING_NAMES
from rpc_transport.protocol import SCORE_CLASSES

if TYPE_CHECKING:
    import tritonclient.http as httpclient


DEFAULT_ITEM_QUANTILES = "0:2,0.25:50,0.5:150,0.75:200,0.99:350,1:500"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="localhost:18000")
    parser.add_argument("--model", default="sglang_mis_rpc")
    parser.add_argument("--profile", default="production-mixed")
    parser.add_argument("--item-quantiles", default=DEFAULT_ITEM_QUANTILES)
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--warmups", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


def parse_item_quantiles(value: str) -> list[tuple[float, int]]:
    points: list[tuple[float, int]] = []
    for entry in value.split(","):
        fields = entry.strip().split(":", maxsplit=1)
        if len(fields) != 2:
            raise ValueError(f"invalid quantile point: {entry!r}")
        points.append((float(fields[0]), int(fields[1])))

    if len(points) < 2 or points[0][0] != 0 or points[-1][0] != 1:
        raise ValueError("item quantiles must start at 0 and end at 1")
    for index, (quantile, items) in enumerate(points):
        if not 0 <= quantile <= 1:
            raise ValueError("quantiles must be between 0 and 1")
        if items <= 0:
            raise ValueError("item counts must be positive")
        if index and quantile <= points[index - 1][0]:
            raise ValueError("quantiles must be strictly increasing")
        if index and items < points[index - 1][1]:
            raise ValueError("item counts must be nondecreasing")
    return points


def generate_item_counts(
    points: list[tuple[float, int]], count: int, seed: int
) -> list[int]:
    if count <= 0:
        return []
    positions = np.asarray([0.5]) if count == 1 else np.linspace(0, 1, count)
    quantiles = np.asarray([point[0] for point in points], dtype=np.float64)
    item_values = np.asarray([point[1] for point in points], dtype=np.float64)
    counts = np.rint(np.interp(positions, quantiles, item_values)).astype(np.int64)
    np.random.default_rng(seed).shuffle(counts)
    return [int(value) for value in counts]


def percentile(values: list[float] | list[int], quantile: float) -> float:
    return float(np.percentile(np.asarray(values), quantile))


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean": mean(values),
        "p25": percentile(values, 25),
        "p50": median(values),
        "p75": percentile(values, 75),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": max(values),
    }


def prepare_request(
    request_index: int, items: int, seed: int
) -> tuple[int, int, list[httpclient.InferInput]]:
    from client import build_inputs, fp32_to_bf16_bits

    rng = np.random.default_rng(seed + request_index)
    query_ids = rng.choice(np.arange(100, 9000, dtype=np.int64), size=10, replace=False)
    item_embeds = (rng.standard_normal((items, 1024), dtype=np.float32) * 0.02).astype(
        np.float32
    )
    arrays = [
        ("QUERY_IDS", query_ids, "INT64"),
        ("ITEM_EMBEDS_BF16_BITS", fp32_to_bf16_bits(item_embeds), "UINT16"),
        ("APPLY_SOFTMAX", np.asarray([True], dtype=np.bool_), "BOOL"),
    ]
    return request_index, items, build_inputs(arrays)


def infer_once(
    args: argparse.Namespace,
    prepared: tuple[int, int, list[httpclient.InferInput]],
) -> dict[str, object]:
    import tritonclient.http as httpclient

    from client import get_client

    request_index, items, inputs = prepared
    outputs = [
        httpclient.InferRequestedOutput("SCORES", binary_data=True),
        httpclient.InferRequestedOutput("PROMPT_TOKENS", binary_data=True),
        httpclient.InferRequestedOutput("RPC_TIMINGS_NS", binary_data=True),
    ]
    started = time.perf_counter()
    result = get_client(args.url).infer(
        model_name=args.model,
        inputs=inputs,
        outputs=outputs,
        request_id=str(request_index),
    )
    latency_ms = (time.perf_counter() - started) * 1000
    scores = result.as_numpy("SCORES")
    if scores.shape != (items, SCORE_CLASSES):
        raise RuntimeError(f"unexpected SCORES shape: {scores.shape}")
    timing_values = result.as_numpy("RPC_TIMINGS_NS").reshape(-1)
    if timing_values.size != len(TRITON_RPC_TIMING_NAMES):
        raise RuntimeError(f"unexpected RPC_TIMINGS_NS size: {timing_values.size}")
    return {
        "items": items,
        "latency_ms": latency_ms,
        "rpc_timings": {
            name: int(value)
            for name, value in zip(TRITON_RPC_TIMING_NAMES, timing_values, strict=True)
        },
    }


def summarize_item_buckets(
    results: list[dict[str, object]], points: list[tuple[float, int]]
) -> list[dict[str, object]]:
    upper_bounds = sorted({items for quantile, items in points if 0 < quantile < 1})
    buckets: list[dict[str, object]] = []
    lower = points[0][1]
    for upper in [*upper_bounds, None]:
        selected = [
            result
            for result in results
            if int(result["items"]) >= lower
            and (upper is None or int(result["items"]) <= upper)
        ]
        if selected:
            latencies = [float(result["latency_ms"]) for result in selected]
            buckets.append(
                {
                    "items": f"{lower}+" if upper is None else f"{lower}-{upper}",
                    "requests": len(selected),
                    "mean_items": mean(int(result["items"]) for result in selected),
                    "latency_ms": summarize(latencies),
                }
            )
        if upper is not None:
            lower = upper + 1
    return buckets


def summarize_outliers(results: list[dict[str, object]]) -> dict[str, object]:
    slowest = sorted(
        results, key=lambda result: float(result["latency_ms"]), reverse=True
    )[:10]
    return {
        "over_100_ms": sum(float(result["latency_ms"]) > 100 for result in results),
        "over_200_ms": sum(float(result["latency_ms"]) > 200 for result in results),
        "slowest_requests": [
            {
                "items": int(result["items"]),
                "latency_ms": float(result["latency_ms"]),
                "rpc_total_ms": int(result["rpc_timings"]["rpc_total_ns"]) / 1_000_000,  # type: ignore[index]
                "server_engine_ms": int(
                    result["rpc_timings"]["server_engine_ns"]  # type: ignore[index]
                )
                / 1_000_000,
            }
            for result in slowest
        ],
    }


def main() -> None:
    args = parse_args()
    if args.requests <= 0 or args.warmups < 0 or args.concurrency <= 0:
        raise ValueError(
            "requests and concurrency must be positive; warmups must be nonnegative"
        )
    points = parse_item_quantiles(args.item_quantiles)
    measured_counts = generate_item_counts(points, args.requests, args.seed)
    warmup_counts = generate_item_counts(points, args.warmups, args.seed - 1)

    preparation_started = time.perf_counter()
    warmups = [
        prepare_request(-index - 1, items, args.seed)
        for index, items in enumerate(warmup_counts)
    ]
    measured = [
        prepare_request(index, items, args.seed)
        for index, items in enumerate(measured_counts)
    ]
    input_preparation_seconds = time.perf_counter() - preparation_started

    for prepared in warmups:
        infer_once(args, prepared)

    wall_started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        results = list(executor.map(lambda value: infer_once(args, value), measured))
    wall_seconds = time.perf_counter() - wall_started

    latencies = [float(result["latency_ms"]) for result in results]
    total_items = sum(measured_counts)
    timing_summary = {}
    for name in TRITON_RPC_TIMING_NAMES:
        if name == "rpc_attempts":
            continue
        values = [
            int(result["rpc_timings"][name]) / 1_000_000  # type: ignore[index]
            for result in results
        ]
        timing_summary[name.removesuffix("_ns") + "_ms"] = summarize(values)

    item_values = [float(value) for value in measured_counts]
    summary = {
        "profile": args.profile,
        "path": "triton-binary-rpc",
        "requested_item_quantiles": [
            {"quantile": quantile, "items": items} for quantile, items in points
        ],
        "actual_items": {
            "min": min(measured_counts),
            "mean": mean(measured_counts),
            "p25": percentile(item_values, 25),
            "p50": percentile(item_values, 50),
            "p75": percentile(item_values, 75),
            "p99": percentile(item_values, 99),
            "max": max(measured_counts),
        },
        "requests": args.requests,
        "warmups": args.warmups,
        "concurrency": args.concurrency,
        "embedding_format": "bf16-bits",
        "total_items": total_items,
        "total_embedding_bytes": total_items * 1024 * 2,
        "input_preparation_seconds": input_preparation_seconds,
        "latency_ms": summarize(latencies),
        "wall_seconds": wall_seconds,
        "requests_per_second": args.requests / wall_seconds,
        "items_per_second": total_items / wall_seconds,
        "serial_items_per_second": total_items / (sum(latencies) / 1000),
        "latency_by_item_bucket": summarize_item_buckets(results, points),
        "latency_outliers": summarize_outliers(results),
        "rpc_timing_ms": timing_summary,
        "rpc_attempts_max": max(
            int(result["rpc_timings"]["rpc_attempts"])  # type: ignore[index]
            for result in results
        ),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
