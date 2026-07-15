from __future__ import annotations

from email.message import Message
from typing import Mapping

import numpy as np


CONTENT_TYPE = "application/octet-stream"
QUERY_DTYPE = np.dtype("<i8")
BF16_BITS_DTYPE = np.dtype("<u2")
FP32_DTYPE = np.dtype("<f4")
SCORES_DTYPE = np.dtype("<f4")
SCORE_CLASSES = 3

HEADER_QUERY_TOKENS = "X-MIS-Query-Tokens"
HEADER_ITEMS = "X-MIS-Items"
HEADER_WIDTH = "X-MIS-Width"
HEADER_EMBEDDING_DTYPE = "X-MIS-Embedding-Dtype"
HEADER_APPLY_SOFTMAX = "X-MIS-Apply-Softmax"
HEADER_PROMPT_TOKENS = "X-MIS-Prompt-Tokens"
HEADER_SERVER_NS = "X-MIS-Server-Ns"
HEADER_READ_DECODE_NS = "X-MIS-Read-Decode-Ns"
HEADER_ENCODE_NS = "X-MIS-Encode-Ns"
HEADER_PREWRITE_NS = "X-MIS-Prewrite-Ns"


def _header(headers: Mapping[str, str] | Message, name: str) -> str:
    value = headers.get(name)
    if value is None:
        raise ValueError(f"missing required HTTP header {name}")
    return str(value)


def _positive_int_header(
    headers: Mapping[str, str] | Message, name: str, *, maximum: int
) -> int:
    try:
        value = int(_header(headers, name))
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error
    if value <= 0 or value > maximum:
        raise ValueError(f"{name} must be between 1 and {maximum}")
    return value


def normalize_request_arrays(
    query_ids: np.ndarray, embeddings: np.ndarray
) -> tuple[np.ndarray, np.ndarray, str]:
    query = np.ascontiguousarray(query_ids, dtype=QUERY_DTYPE).reshape(-1)
    embedding_array = np.asarray(embeddings)
    if embedding_array.dtype == np.uint16:
        embedding_dtype = "bf16-bits"
        wire_dtype = BF16_BITS_DTYPE
    elif embedding_array.dtype == np.float32:
        embedding_dtype = "fp32"
        wire_dtype = FP32_DTYPE
    else:
        raise ValueError("embeddings must use uint16 BF16 bits or float32")
    if embedding_array.ndim != 2:
        raise ValueError("embeddings must have rank 2")
    normalized_embeddings = np.ascontiguousarray(embedding_array, dtype=wire_dtype)
    if query.size == 0:
        raise ValueError("query_ids must not be empty")
    if normalized_embeddings.shape[0] == 0:
        raise ValueError("embeddings must contain at least one item")
    if normalized_embeddings.shape[1] == 0:
        raise ValueError("embedding width must be positive")
    return query, normalized_embeddings, embedding_dtype


def request_headers(
    query_ids: np.ndarray,
    embeddings: np.ndarray,
    embedding_dtype: str,
    apply_softmax: bool,
) -> dict[str, str]:
    content_length = int(query_ids.nbytes + embeddings.nbytes)
    return {
        "Content-Type": CONTENT_TYPE,
        "Content-Length": str(content_length),
        HEADER_QUERY_TOKENS: str(query_ids.size),
        HEADER_ITEMS: str(embeddings.shape[0]),
        HEADER_WIDTH: str(embeddings.shape[1]),
        HEADER_EMBEDDING_DTYPE: embedding_dtype,
        HEADER_APPLY_SOFTMAX: "1" if apply_softmax else "0",
    }


def decode_request(
    headers: Mapping[str, str] | Message,
    body: bytes,
    *,
    max_query_tokens: int,
    max_items: int,
    expected_width: int,
    max_body_bytes: int,
) -> dict[str, np.ndarray]:
    query_tokens = _positive_int_header(
        headers, HEADER_QUERY_TOKENS, maximum=max_query_tokens
    )
    items = _positive_int_header(headers, HEADER_ITEMS, maximum=max_items)
    width = _positive_int_header(headers, HEADER_WIDTH, maximum=expected_width)
    if width != expected_width:
        raise ValueError(f"embedding width must be {expected_width}")

    embedding_dtype_name = _header(headers, HEADER_EMBEDDING_DTYPE)
    if embedding_dtype_name == "bf16-bits":
        embedding_dtype = BF16_BITS_DTYPE
        embedding_name = "ITEM_EMBEDS_BF16_BITS"
    elif embedding_dtype_name == "fp32":
        embedding_dtype = FP32_DTYPE
        embedding_name = "ITEM_EMBEDS"
    else:
        raise ValueError(f"{HEADER_EMBEDDING_DTYPE} must be bf16-bits or fp32")
    apply_softmax_value = _header(headers, HEADER_APPLY_SOFTMAX)
    if apply_softmax_value not in {"0", "1"}:
        raise ValueError(f"{HEADER_APPLY_SOFTMAX} must be 0 or 1")

    expected_bytes = query_tokens * QUERY_DTYPE.itemsize
    expected_bytes += items * width * embedding_dtype.itemsize
    if expected_bytes > max_body_bytes:
        raise ValueError("request body exceeds configured byte limit")
    if len(body) != expected_bytes:
        raise ValueError(
            f"request body size mismatch: expected {expected_bytes}, got {len(body)}"
        )

    query_bytes = query_tokens * QUERY_DTYPE.itemsize
    query_ids = np.frombuffer(body, dtype=QUERY_DTYPE, count=query_tokens)
    embeddings = np.frombuffer(
        body,
        dtype=embedding_dtype,
        count=items * width,
        offset=query_bytes,
    ).reshape(items, width)
    return {
        "QUERY_IDS": query_ids,
        embedding_name: embeddings,
        "APPLY_SOFTMAX": np.asarray([apply_softmax_value == "1"], dtype=np.bool_),
    }


def encode_response(
    outputs: Mapping[str, np.ndarray], server_ns: int
) -> tuple[dict[str, str], bytes]:
    scores = np.ascontiguousarray(outputs["SCORES"], dtype=SCORES_DTYPE)
    if scores.ndim != 2 or scores.shape[1] != SCORE_CLASSES:
        raise RuntimeError(f"unexpected SCORES shape {scores.shape}")
    prompt_tokens_array = np.asarray(outputs["PROMPT_TOKENS"], dtype=np.int64)
    if prompt_tokens_array.size != 1:
        raise RuntimeError("PROMPT_TOKENS must contain exactly one value")
    body = scores.tobytes(order="C")
    return {
        "Content-Type": CONTENT_TYPE,
        "Content-Length": str(len(body)),
        HEADER_ITEMS: str(scores.shape[0]),
        HEADER_PROMPT_TOKENS: str(int(prompt_tokens_array.reshape(-1)[0])),
        HEADER_SERVER_NS: str(int(server_ns)),
    }, body


def decode_response(
    headers: Mapping[str, str] | Message, body: bytes
) -> tuple[dict[str, np.ndarray], int]:
    items = _positive_int_header(headers, HEADER_ITEMS, maximum=1_000_000)
    prompt_tokens = int(_header(headers, HEADER_PROMPT_TOKENS))
    server_ns = int(_header(headers, HEADER_SERVER_NS))
    expected_bytes = items * SCORE_CLASSES * SCORES_DTYPE.itemsize
    if len(body) != expected_bytes:
        raise RuntimeError(
            f"response body size mismatch: expected {expected_bytes}, got {len(body)}"
        )
    # Triton's Python backend expects a normal writable NumPy output buffer.
    scores = (
        np.frombuffer(body, dtype=SCORES_DTYPE).reshape(items, SCORE_CLASSES).copy()
    )
    return {
        "SCORES": scores,
        "PROMPT_TOKENS": np.asarray([prompt_tokens], dtype=np.int64),
    }, server_ns


def decode_server_timings(
    headers: Mapping[str, str] | Message,
) -> dict[str, int]:
    """Decode optional server timing headers without requiring instrumentation."""

    def optional_ns(name: str) -> int:
        value = headers.get(name)
        if value is None:
            return 0
        parsed = int(str(value))
        if parsed < 0:
            raise RuntimeError(f"{name} must not be negative")
        return parsed

    return {
        "server_read_decode_ns": optional_ns(HEADER_READ_DECODE_NS),
        "server_engine_ns": optional_ns(HEADER_SERVER_NS),
        "server_encode_ns": optional_ns(HEADER_ENCODE_NS),
        "server_prewrite_ns": optional_ns(HEADER_PREWRITE_NS),
    }
