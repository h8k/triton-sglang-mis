"""Standalone Triton Python backend for the SGLang MIS binary protocol."""

from __future__ import annotations

import http.client
import os
from typing import Any

import numpy as np
import triton_python_backend_utils as pb_utils


WIDTH = 1024
SCORE_CLASSES = 3
MAX_ITEMS = 500
MAX_QUERY_TOKENS = 4096


class BinaryClient:
    def __init__(self) -> None:
        self.host = os.environ.get("SGLANG_RPC_HOST", "127.0.0.1")
        self.port = int(os.environ.get("SGLANG_RPC_PORT", "19000"))
        self.timeout = float(os.environ.get("SGLANG_RPC_TIMEOUT", "120"))
        self.connection: http.client.HTTPConnection | None = None

    def _connect(self) -> http.client.HTTPConnection:
        if self.connection is None:
            self.connection = http.client.HTTPConnection(
                self.host, self.port, timeout=self.timeout
            )
        return self.connection

    def close(self) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def score(
        self, query_ids: np.ndarray, embeddings: np.ndarray, apply_softmax: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        query = np.ascontiguousarray(query_ids, dtype="<i8").reshape(-1)
        embedding_array = np.asarray(embeddings)
        if embedding_array.dtype != np.uint16:
            raise ValueError("ITEM_EMBEDS_BF16_BITS must use uint16")
        embedding_array = np.ascontiguousarray(embedding_array, dtype="<u2")
        if not 1 <= query.size <= MAX_QUERY_TOKENS:
            raise ValueError("invalid query token count")
        if embedding_array.ndim != 2 or embedding_array.shape[1] != WIDTH:
            raise ValueError("embeddings must have shape [items, 1024]")
        if not 1 <= embedding_array.shape[0] <= MAX_ITEMS:
            raise ValueError("invalid document count")

        headers = {
            "Content-Type": "application/octet-stream",
            "Content-Length": str(query.nbytes + embedding_array.nbytes),
            "X-MIS-Query-Tokens": str(query.size),
            "X-MIS-Items": str(embedding_array.shape[0]),
            "X-MIS-Width": str(WIDTH),
            "X-MIS-Embedding-Dtype": "bf16-bits",
            "X-MIS-Apply-Softmax": "1" if apply_softmax else "0",
        }
        for attempt in range(2):
            connection = self._connect()
            try:
                connection.putrequest("POST", "/v1/score-binary")
                for name, value in headers.items():
                    connection.putheader(name, value)
                connection.endheaders()
                connection.send(memoryview(query).cast("B"))
                connection.send(memoryview(embedding_array).cast("B"))
                response = connection.getresponse()
                body = response.read()
                if response.status != 200:
                    raise RuntimeError(
                        f"SGLang RPC {response.status}: "
                        + body.decode("utf-8", errors="replace")
                    )
                items = int(response.getheader("X-MIS-Items", "-1"))
                if (
                    items != embedding_array.shape[0]
                    or len(body) != items * SCORE_CLASSES * 4
                ):
                    raise RuntimeError("invalid SGLang response shape")
                scores = (
                    np.frombuffer(body, dtype="<f4")
                    .reshape(items, SCORE_CLASSES)
                    .copy()
                )
                prompt_tokens = np.asarray(
                    [int(response.getheader("X-MIS-Prompt-Tokens", "-1"))],
                    dtype=np.int64,
                )
                return scores, prompt_tokens
            except (OSError, http.client.HTTPException):
                self.close()
                if attempt == 1:
                    raise
        raise AssertionError("unreachable")


class TritonPythonModel:
    def initialize(self, args: dict[str, str]) -> None:
        del args
        self.client = BinaryClient()

    def execute(self, requests: list[Any]) -> list[Any]:
        responses = []
        for request in requests:
            try:
                query = pb_utils.get_input_tensor_by_name(request, "QUERY_IDS")
                embeddings = pb_utils.get_input_tensor_by_name(
                    request, "ITEM_EMBEDS_BF16_BITS"
                )
                if query is None or embeddings is None:
                    raise ValueError("QUERY_IDS and ITEM_EMBEDS_BF16_BITS are required")
                softmax_tensor = pb_utils.get_input_tensor_by_name(
                    request, "APPLY_SOFTMAX"
                )
                apply_softmax = (
                    True
                    if softmax_tensor is None
                    else bool(np.asarray(softmax_tensor.as_numpy()).item())
                )
                scores, prompt_tokens = self.client.score(
                    query.as_numpy(), embeddings.as_numpy(), apply_softmax
                )
                responses.append(
                    pb_utils.InferenceResponse(
                        output_tensors=[
                            pb_utils.Tensor("SCORES", scores),
                            pb_utils.Tensor("PROMPT_TOKENS", prompt_tokens),
                        ]
                    )
                )
            except Exception as error:
                responses.append(
                    pb_utils.InferenceResponse(error=pb_utils.TritonError(str(error)))
                )
        return responses

    def finalize(self) -> None:
        self.client.close()
