from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

import numpy as np
import triton_python_backend_utils as pb_utils


_RPC_PACKAGE_ROOT = os.environ.get("RPC_PACKAGE_ROOT", "/opt/sglang-rpc")
if _RPC_PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, _RPC_PACKAGE_ROOT)

from rpc_transport.http_client import MISRPCClient  # noqa: E402


def _parameter(model_config: dict[str, Any], name: str, default: str) -> str:
    configured = model_config.get("parameters", {}).get(name)
    if configured is None:
        return default
    return str(configured["string_value"])


class TritonPythonModel:
    """CPU-only Triton facade for the isolated SGLang scoring service."""

    def initialize(self, args: dict[str, str]) -> None:
        model_config = json.loads(args["model_config"])
        endpoint = _parameter(
            model_config,
            "RPC_ENDPOINT",
            os.environ.get("SGLANG_RPC_ENDPOINT", "http://sglang:19000"),
        )
        timeout_seconds = float(_parameter(model_config, "RPC_TIMEOUT_SECONDS", "120"))
        self._client = MISRPCClient(endpoint, timeout_seconds)

    @staticmethod
    def _optional_input(request: Any, name: str) -> np.ndarray | None:
        tensor = pb_utils.get_input_tensor_by_name(request, name)
        return None if tensor is None else tensor.as_numpy()

    def execute(self, requests: list[Any]) -> list[Any]:
        responses = []
        for request in requests:
            execute_started_ns = time.perf_counter_ns()
            try:
                query_tensor = pb_utils.get_input_tensor_by_name(request, "QUERY_IDS")
                if query_tensor is None:
                    raise ValueError("QUERY_IDS is required")
                fp32_embeddings = self._optional_input(request, "ITEM_EMBEDS")
                bf16_embeddings = self._optional_input(request, "ITEM_EMBEDS_BF16_BITS")
                if (fp32_embeddings is None) == (bf16_embeddings is None):
                    raise ValueError(
                        "exactly one of ITEM_EMBEDS or ITEM_EMBEDS_BF16_BITS "
                        "must be provided"
                    )
                embeddings = (
                    bf16_embeddings if bf16_embeddings is not None else fp32_embeddings
                )
                apply_softmax_tensor = self._optional_input(request, "APPLY_SOFTMAX")
                apply_softmax = (
                    True
                    if apply_softmax_tensor is None
                    else bool(np.asarray(apply_softmax_tensor).item())
                )
                outputs, rpc_timings = self._client.score_with_timings(
                    query_tensor.as_numpy(), embeddings, apply_softmax
                )
                proxy_pre_output_ns = time.perf_counter_ns() - execute_started_ns
                timing_values = np.concatenate(
                    (
                        np.asarray([proxy_pre_output_ns], dtype=np.int64),
                        rpc_timings.as_array(),
                    )
                )
                responses.append(
                    pb_utils.InferenceResponse(
                        output_tensors=[
                            pb_utils.Tensor("SCORES", outputs["SCORES"]),
                            pb_utils.Tensor("PROMPT_TOKENS", outputs["PROMPT_TOKENS"]),
                            pb_utils.Tensor("RPC_TIMINGS_NS", timing_values),
                        ]
                    )
                )
            except BaseException as error:
                responses.append(
                    pb_utils.InferenceResponse(error=pb_utils.TritonError(str(error)))
                )
        return responses

    def finalize(self) -> None:
        self._client.close()
