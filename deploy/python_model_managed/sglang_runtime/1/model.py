from __future__ import annotations

import json
from typing import Any

import numpy as np
import triton_python_backend_utils as pb_utils

from manager import ManagedSGLang


class TritonPythonModel:
    """Lifecycle-only controller for one isolated SGLang process."""

    def initialize(self, args: dict[str, str]) -> None:
        model_config = json.loads(args["model_config"])
        instance_groups = model_config.get("instance_group", [])
        instance_count = sum(int(group.get("count", 1)) for group in instance_groups)
        if len(instance_groups) != 1 or instance_count != 1:
            raise ValueError(
                "sglang_runtime requires exactly one Triton model instance"
            )
        self.manager = ManagedSGLang(model_config, args["model_name"])
        self.manager.start()

    def execute(self, requests: list[Any]) -> list[Any]:
        ready = np.asarray([self.manager.is_healthy()], dtype=np.bool_)
        return [
            pb_utils.InferenceResponse(
                output_tensors=[pb_utils.Tensor("READY", ready.copy())]
            )
            for _ in requests
        ]

    def finalize(self) -> None:
        manager = getattr(self, "manager", None)
        if manager is not None:
            manager.stop()
