"""One-instance Triton model that owns SGLang and serves inference."""

from __future__ import annotations

import json

from manager import ManagedSGLang
from proxy import TritonPythonModel as ProxyModel


class TritonPythonModel(ProxyModel):
    """Combine lifecycle ownership and binary-RPC inference in one instance."""

    def initialize(self, args: dict[str, str]) -> None:
        model_config = json.loads(args["model_config"])
        instance_groups = model_config.get("instance_group", [])
        instance_count = sum(int(group.get("count", 1)) for group in instance_groups)
        if len(instance_groups) != 1 or instance_count != 1:
            raise ValueError(
                "managed single-model deployment requires exactly one instance"
            )

        self.manager = ManagedSGLang(model_config, args["model_name"])
        try:
            self.manager.start()
            super().initialize(args)
        except BaseException:
            self.manager.stop()
            raise

    def finalize(self) -> None:
        try:
            super().finalize()
        finally:
            manager = getattr(self, "manager", None)
            if manager is not None:
                manager.stop()
