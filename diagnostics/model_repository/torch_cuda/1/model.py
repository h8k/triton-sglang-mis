import gc

import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        import torch

        self._torch = torch
        self._tensor = torch.ones(1024, device="cuda")
        torch.cuda.synchronize()

    def execute(self, requests):
        responses = []
        for request in requests:
            value = pb_utils.get_input_tensor_by_name(request, "INPUT")
            responses.append(
                pb_utils.InferenceResponse(
                    output_tensors=[pb_utils.Tensor("OUTPUT", value.as_numpy())]
                )
            )
        return responses

    def finalize(self):
        self._tensor = None
        self._torch.cuda.empty_cache()
        self._torch = None
        gc.collect()
