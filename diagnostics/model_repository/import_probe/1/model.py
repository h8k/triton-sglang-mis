import gc
import importlib
import os

import numpy as np
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        # Diagnostic only: keep the instance reachable until interpreter
        # shutdown to distinguish Stub::~Stub model-instance destruction from
        # extension-module shutdown.
        import builtins

        builtins._triton_import_probe_keepalive = self

    def execute(self, requests):
        responses = []
        for request in requests:
            module_tensor = pb_utils.get_input_tensor_by_name(request, "MODULE")
            module_name = module_tensor.as_numpy().reshape(-1)[0].decode("utf-8")
            importlib.import_module(module_name)
            pb_utils.Logger.log_info(f"[import-probe] imported {module_name}")
            responses.append(
                pb_utils.InferenceResponse(
                    output_tensors=[
                        pb_utils.Tensor(
                            "IMPORTED", np.asarray([module_name], dtype=object)
                        )
                    ]
                )
            )
        return responses

    def finalize(self):
        gc.disable()
        gc.collect()
        # The Python backend has already sent FinalizeResponse to its parent at
        # this point. Avoid the embedded-interpreter destructor path under test.
        os._exit(0)
