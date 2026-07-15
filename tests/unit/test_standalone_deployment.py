from __future__ import annotations

import importlib.util
from pathlib import Path
import socket
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from deploy.common.sglang.shim import decode_request, encode_response


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_triton_model() -> types.ModuleType:
    pb_utils = types.ModuleType("triton_python_backend_utils")
    previous = sys.modules.get("triton_python_backend_utils")
    sys.modules["triton_python_backend_utils"] = pb_utils
    try:
        path = PROJECT_ROOT / "deploy" / "common" / "triton_model" / "1" / "model.py"
        spec = importlib.util.spec_from_file_location("standalone_triton_model", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if previous is None:
            sys.modules.pop("triton_python_backend_utils", None)
        else:
            sys.modules["triton_python_backend_utils"] = previous


def test_common_runtime_contains_exactly_four_payload_files() -> None:
    root = PROJECT_ROOT / "deploy" / "common"
    payloads = sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and path.name != "README.md"
        and "__pycache__" not in path.parts
    )
    assert payloads == [
        "sglang/model.json",
        "sglang/shim.py",
        "triton_model/1/model.py",
        "triton_model/config.pbtxt",
    ]


def test_common_is_the_only_copy_of_the_minimal_runtime() -> None:
    assert not (PROJECT_ROOT / "company_deployment" / "sglang" / "shim.py").exists()
    assert not (PROJECT_ROOT / "minimal_sglang_shim" / "sglang_shim.py").exists()


def test_two_container_compose_gives_the_gpu_only_to_sglang() -> None:
    compose = (PROJECT_ROOT / "deploy" / "two_container" / "compose.yml").read_text()
    assert compose.count("driver: nvidia") == 1
    assert "../common/sglang:/opt/mis:ro" in compose
    assert "../common/triton_model:/models/sglang_mis_rpc:ro" in compose
    assert "SGLANG_RPC_HOST: sglang" in compose
    assert "--allow-gpu-metrics=false" in compose


def test_single_container_keeps_sglang_out_of_triton_process() -> None:
    root = PROJECT_ROOT / "deploy" / "single_container"
    dockerfile = (root / "Dockerfile").read_text()
    entrypoint = (root / "entrypoint.py").read_text()
    compose = (PROJECT_ROOT / "deploy" / "single_container" / "compose.yml").read_text()

    assert dockerfile.startswith("FROM nvcr.io/nvidia/tritonserver:26.05-py3")
    assert "SGLANG_RPC_HOST=127.0.0.1" in dockerfile
    assert "SGLANG_SHIM_HOST=127.0.0.1" in dockerfile
    assert 'ENTRYPOINT ["/usr/bin/tini"' in dockerfile
    assert "import sglang" not in entrypoint
    assert '"/opt/sglang-runtime/bin/python"' in entrypoint
    assert 'env["PATH"]' in entrypoint
    assert "def warmup()" in entrypoint
    assert "items = 300" in entrypoint
    assert "warmup()" in entrypoint
    assert '"/opt/tritonserver/bin/tritonserver"' in entrypoint
    assert "start_new_session=True" in entrypoint
    assert "os.killpg" in entrypoint
    assert "failures == 3" in entrypoint
    assert compose.count("driver: nvidia") == 1
    assert "18000:8000" in compose


def test_common_model_config_matches_validated_runtime() -> None:
    assert (
        PROJECT_ROOT / "deploy" / "common" / "sglang" / "model.json"
    ).read_text() == (
        PROJECT_ROOT / "model_repository" / "sglang_mis" / "1" / "model.json"
    ).read_text()


def test_common_triton_model_is_self_contained_and_bf16_only() -> None:
    root = PROJECT_ROOT / "deploy" / "common" / "triton_model"
    source = (root / "1" / "model.py").read_text()
    config = (root / "config.pbtxt").read_text()
    assert "rpc_transport" not in source
    assert '"127.0.0.1"' in source
    assert "ITEM_EMBEDS_BF16_BITS" in source
    assert "ITEM_EMBEDS" not in config.replace("ITEM_EMBEDS_BF16_BITS", "")
    assert "RPC_TIMINGS_NS" not in config
    assert "count: 8" in config


def test_standalone_triton_client_matches_wire_and_retries_stale_socket() -> None:
    model = load_triton_model()
    received: list[object] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, format_string: str, *args: object) -> None:
            del format_string, args

        def do_POST(self) -> None:  # noqa: N802
            if not received:
                received.append("stale")
                self.connection.shutdown(socket.SHUT_RDWR)
                self.connection.close()
                return
            body = self.rfile.read(int(self.headers["Content-Length"]))
            query, embeddings, apply_softmax = decode_request(self.headers, body)
            received.append((query.copy(), embeddings.copy(), apply_softmax))
            headers, response = encode_response(
                np.asarray([[0.25, 0.5, 0.75]], dtype=np.float32), 13, 123
            )
            self.send_response(200)
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(response)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = model.BinaryClient()
    client.host = "127.0.0.1"
    client.port = server.server_port
    client.timeout = 2
    try:
        scores, prompt_tokens = client.score(
            np.asarray([101, 102], dtype=np.int64),
            np.asarray([[0x3F80] * 1024], dtype=np.uint16),
            True,
        )
    finally:
        client.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    np.testing.assert_allclose(scores, [[0.25, 0.5, 0.75]])
    np.testing.assert_array_equal(prompt_tokens, [13])
    assert received[0] == "stale"
    query, embeddings, apply_softmax = received[1]
    np.testing.assert_array_equal(query, [101, 102])
    np.testing.assert_array_equal(embeddings, [[0x3F80] * 1024])
    assert apply_softmax is True


def test_standalone_triton_adapter_builds_outputs_and_errors() -> None:
    module = load_triton_model()

    class Tensor:
        def __init__(self, name: str, value: np.ndarray) -> None:
            self.name = name
            self.value = value

        def as_numpy(self) -> np.ndarray:
            return self.value

    class Response:
        def __init__(
            self, output_tensors: list[Tensor] | None = None, error: object = None
        ) -> None:
            self.output_tensors = output_tensors or []
            self.error = error

    module.pb_utils.get_input_tensor_by_name = lambda request, name: request.get(name)
    module.pb_utils.Tensor = Tensor
    module.pb_utils.InferenceResponse = Response
    module.pb_utils.TritonError = RuntimeError

    class Client:
        def score(
            self, query: np.ndarray, embeddings: np.ndarray, apply_softmax: bool
        ) -> tuple[np.ndarray, np.ndarray]:
            np.testing.assert_array_equal(query, [101, 102])
            assert embeddings.shape == (1, 1024)
            assert apply_softmax is True
            return (
                np.asarray([[0.25, 0.5, 0.75]], dtype=np.float32),
                np.asarray([13], dtype=np.int64),
            )

    adapter = module.TritonPythonModel()
    adapter.client = Client()
    valid = {
        "QUERY_IDS": Tensor("QUERY_IDS", np.asarray([101, 102], dtype=np.int64)),
        "ITEM_EMBEDS_BF16_BITS": Tensor(
            "ITEM_EMBEDS_BF16_BITS", np.zeros((1, 1024), dtype=np.uint16)
        ),
    }
    good, bad = adapter.execute([valid, {}])

    assert [tensor.name for tensor in good.output_tensors] == [
        "SCORES",
        "PROMPT_TOKENS",
    ]
    assert good.error is None
    assert isinstance(bad.error, RuntimeError)
