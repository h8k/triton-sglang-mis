import gc

import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        import sglang

        self._sglang = sglang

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
        self._sglang = None
        gc.collect()
