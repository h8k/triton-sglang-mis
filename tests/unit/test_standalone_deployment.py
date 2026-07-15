from __future__ import annotations

import importlib.util
from pathlib import Path
import socket
import sys
import threading
import time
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


def load_managed_manager() -> types.ModuleType:
    pb_utils = types.ModuleType("triton_python_backend_utils")
    previous = sys.modules.get("triton_python_backend_utils")
    sys.modules["triton_python_backend_utils"] = pb_utils
    try:
        path = (
            PROJECT_ROOT
            / "deploy"
            / "python_model_managed"
            / "sglang_runtime"
            / "1"
            / "manager.py"
        )
        spec = importlib.util.spec_from_file_location("managed_sglang_manager", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if previous is None:
            sys.modules.pop("triton_python_backend_utils", None)
        else:
            sys.modules["triton_python_backend_utils"] = previous


def load_runtime_model(
    manager_class: type,
) -> tuple[types.ModuleType, types.ModuleType]:
    pb_utils = types.ModuleType("triton_python_backend_utils")
    manager_module = types.ModuleType("manager")
    manager_module.ManagedSGLang = manager_class

    class Tensor:
        def __init__(self, name: str, value: np.ndarray) -> None:
            self.name = name
            self.value = value

    class InferenceResponse:
        def __init__(self, output_tensors: list[Tensor]) -> None:
            self.output_tensors = output_tensors

    pb_utils.Tensor = Tensor
    pb_utils.InferenceResponse = InferenceResponse
    previous_pb_utils = sys.modules.get("triton_python_backend_utils")
    previous_manager = sys.modules.get("manager")
    sys.modules["triton_python_backend_utils"] = pb_utils
    sys.modules["manager"] = manager_module
    try:
        path = (
            PROJECT_ROOT
            / "deploy"
            / "python_model_managed"
            / "sglang_runtime"
            / "1"
            / "model.py"
        )
        spec = importlib.util.spec_from_file_location("sglang_runtime_model", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, pb_utils
    finally:
        if previous_pb_utils is None:
            sys.modules.pop("triton_python_backend_utils", None)
        else:
            sys.modules["triton_python_backend_utils"] = previous_pb_utils
        if previous_manager is None:
            sys.modules.pop("manager", None)
        else:
            sys.modules["manager"] = previous_manager


def load_single_managed_model(
    manager_class: type, proxy_class: type
) -> types.ModuleType:
    manager_module = types.ModuleType("manager")
    manager_module.ManagedSGLang = manager_class
    proxy_module = types.ModuleType("proxy")
    proxy_module.TritonPythonModel = proxy_class
    previous_manager = sys.modules.get("manager")
    previous_proxy = sys.modules.get("proxy")
    sys.modules["manager"] = manager_module
    sys.modules["proxy"] = proxy_module
    try:
        path = (
            PROJECT_ROOT
            / "deploy"
            / "python_model_managed_single_model"
            / "triton_model"
            / "1"
            / "model.py"
        )
        spec = importlib.util.spec_from_file_location("single_managed_model", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if previous_manager is None:
            sys.modules.pop("manager", None)
        else:
            sys.modules["manager"] = previous_manager
        if previous_proxy is None:
            sys.modules.pop("proxy", None)
        else:
            sys.modules["proxy"] = previous_proxy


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


def test_python_model_managed_separates_owner_from_eight_proxies() -> None:
    root = PROJECT_ROOT / "deploy" / "python_model_managed"
    dockerfile = (root / "Dockerfile").read_text()
    runtime = root / "sglang_runtime"
    runtime_config = (runtime / "config.pbtxt").read_text()
    runtime_model = (runtime / "1" / "model.py").read_text()
    manager = (runtime / "1" / "manager.py").read_text()
    proxy_config = (
        PROJECT_ROOT / "deploy" / "common" / "triton_model" / "config.pbtxt"
    ).read_text()
    proxy_model = (
        PROJECT_ROOT / "deploy" / "common" / "triton_model" / "1" / "model.py"
    ).read_text()
    compose = (root / "compose.yml").read_text()
    shim = (PROJECT_ROOT / "deploy" / "common" / "sglang" / "shim.py").read_text()

    assert dockerfile.startswith("FROM nvcr.io/nvidia/tritonserver:26.05-py3")
    assert "deploy/common/triton_model/" in dockerfile
    assert "deploy/python_model_managed/sglang_runtime/" in dockerfile
    assert 'ENTRYPOINT ["/opt/tritonserver/bin/tritonserver"]' in dockerfile
    assert "--load-model=sglang_runtime" in dockerfile
    assert "--load-model=sglang_mis_rpc" in dockerfile
    assert 'name: "sglang_runtime"' in runtime_config
    assert 'string_value: "sglang_mis_rpc"' in runtime_config
    assert runtime_config.count("count: 1") == 1
    assert "count: 8" in proxy_config
    assert "ManagedSGLang" in runtime_model
    assert "BinaryClient" not in runtime_model
    assert "class ManagedSGLang" in manager
    assert "start_new_session=True" in manager
    assert "os.killpg" in manager
    assert "process.send_signal(signal.SIGTERM)" in manager
    assert "os.killpg(process.pid, signal.SIGKILL)" in manager
    assert "SGLANG_PARENT_PID" in manager
    assert "_wait_for_model_unload" in manager
    assert "triton_python_backend_stub" in manager
    assert "ManagedSGLang" not in proxy_model
    assert "MANAGE_SGLANG_PROCESS" not in proxy_model
    for forbidden_import in (
        "import torch",
        "import sglang",
        "import tvm",
        "import flashinfer",
        "import sgl_kernel",
    ):
        assert forbidden_import not in manager
        assert forbidden_import not in runtime_model
        assert forbidden_import not in proxy_model
    assert "def _monitor_parent" in shim
    assert "def _monitor_engine_children" in shim
    assert "get_all_child_pids" in shim
    assert "os._exit(exit_code)" in shim
    assert "pb_utils.unload_model" in manager
    assert compose.count("driver: nvidia") == 1
    assert "18000:8000" in compose


def test_python_model_managed_single_model_combines_owner_and_proxy() -> None:
    root = PROJECT_ROOT / "deploy" / "python_model_managed_single_model"
    dockerfile = (root / "Dockerfile").read_text()
    config = (root / "triton_model" / "config.pbtxt").read_text()
    model = (root / "triton_model" / "1" / "model.py").read_text()
    compose = (root / "compose.yml").read_text()

    assert dockerfile.startswith("FROM nvcr.io/nvidia/tritonserver:26.05-py3")
    assert "deploy/common/triton_model/1/model.py" in dockerfile
    assert "deploy/python_model_managed/sglang_runtime/1/manager.py" in dockerfile
    assert "--load-model=sglang_mis_rpc" in dockerfile
    assert "--load-model=sglang_runtime" not in dockerfile
    assert 'name: "sglang_mis_rpc"' in config
    assert config.count("count: 1") == 1
    assert "count: 8" not in config
    assert "ManagedSGLang" in model
    assert "ProxyModel" in model
    assert "self.manager.start()" in model
    assert "super().initialize(args)" in model
    assert "self.manager.stop()" in model
    assert compose.count("driver: nvidia") == 1
    assert "18000:8000" in compose


def test_single_managed_model_starts_manager_before_proxy_and_stops_both() -> None:
    events = []

    class FakeManager:
        def __init__(self, model_config: dict, model_name: str) -> None:
            del model_config, model_name

        def start(self) -> None:
            events.append("manager-start")

        def stop(self) -> None:
            events.append("manager-stop")

    class FakeProxy:
        def initialize(self, args: dict[str, str]) -> None:
            del args
            events.append("proxy-start")

        def finalize(self) -> None:
            events.append("proxy-stop")

    module = load_single_managed_model(FakeManager, FakeProxy)
    model = module.TritonPythonModel()
    model.initialize(
        {
            "model_name": "sglang_mis_rpc",
            "model_config": '{"instance_group": [{"count": 1}]}',
        }
    )
    model.finalize()

    assert events == [
        "manager-start",
        "proxy-start",
        "proxy-stop",
        "manager-stop",
    ]


def test_single_managed_model_rejects_multiple_instances() -> None:
    class FakeManager:
        pass

    class FakeProxy:
        pass

    module = load_single_managed_model(FakeManager, FakeProxy)
    with np.testing.assert_raises_regex(ValueError, "exactly one"):
        module.TritonPythonModel().initialize(
            {
                "model_name": "sglang_mis_rpc",
                "model_config": '{"instance_group": [{"count": 8}]}',
            }
        )


def test_managed_sglang_starts_and_stops_an_isolated_process(tmp_path: Path) -> None:
    module = load_managed_manager()
    shim = tmp_path / "fake-shim.py"
    engine_config = tmp_path / "model.json"
    shim.write_text(
        "import pathlib, signal, sys, time\n"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
        "pathlib.Path(sys.argv[1]).write_text('ready')\n"
        "while True:\n"
        "    time.sleep(0.1)\n"
    )
    engine_config.write_text("{}")
    config = {
        "parameters": {
            "SGLANG_PYTHON": {"string_value": sys.executable},
            "SGLANG_SHIM": {"string_value": str(shim)},
            "SGLANG_ENGINE_CONFIG": {"string_value": str(engine_config)},
            "SGLANG_STARTUP_TIMEOUT": {"string_value": "2"},
            "SGLANG_SHUTDOWN_TIMEOUT": {"string_value": "2"},
        }
    }
    manager = module.ManagedSGLang(config, "sglang_runtime")
    warmed_up = []
    manager._healthy = lambda: engine_config.read_text() == "ready"
    manager._warmup = lambda: warmed_up.append(True)

    manager.start()
    process = manager.process
    assert process is not None
    assert process.poll() is None
    assert warmed_up == [True]

    manager.stop()
    assert manager.process is None
    assert process.poll() == 0


def test_runtime_model_owns_one_manager_and_reports_health() -> None:
    managers = []

    class FakeManager:
        def __init__(self, model_config: dict, model_name: str) -> None:
            self.model_config = model_config
            self.model_name = model_name
            self.started = False
            self.stopped = False
            managers.append(self)

        def start(self) -> None:
            self.started = True

        def is_healthy(self) -> bool:
            return self.started and not self.stopped

        def stop(self) -> None:
            self.stopped = True

    module, _ = load_runtime_model(FakeManager)
    model = module.TritonPythonModel()
    model.initialize(
        {
            "model_name": "sglang_runtime",
            "model_config": '{"instance_group": [{"count": 1}]}',
        }
    )

    assert len(managers) == 1
    assert managers[0].started
    response = model.execute([object()])[0]
    assert response.output_tensors[0].name == "READY"
    assert response.output_tensors[0].value.tolist() == [True]

    model.finalize()
    assert managers[0].stopped


def test_runtime_model_rejects_multiple_controller_instances() -> None:
    class FakeManager:
        pass

    module, _ = load_runtime_model(FakeManager)
    model = module.TritonPythonModel()
    with np.testing.assert_raises_regex(ValueError, "exactly one"):
        model.initialize(
            {
                "model_name": "sglang_runtime",
                "model_config": '{"instance_group": [{"count": 2}]}',
            }
        )


def test_managed_sglang_exit_requests_model_unload(tmp_path: Path) -> None:
    module = load_managed_manager()
    shim = tmp_path / "crashing-shim.py"
    engine_config = tmp_path / "model.json"
    shim.write_text(
        "import pathlib, sys, time\n"
        "pathlib.Path(sys.argv[1]).write_text('ready')\n"
        "time.sleep(1)\n"
        "raise SystemExit(7)\n"
    )
    engine_config.write_text("{}")
    config = {
        "parameters": {
            "SGLANG_DEPENDENT_MODELS": {"string_value": "sglang_mis_rpc"},
            "SGLANG_PYTHON": {"string_value": sys.executable},
            "SGLANG_SHIM": {"string_value": str(shim)},
            "SGLANG_ENGINE_CONFIG": {"string_value": str(engine_config)},
            "SGLANG_STARTUP_TIMEOUT": {"string_value": "3"},
            "SGLANG_SHUTDOWN_TIMEOUT": {"string_value": "2"},
        }
    }
    unloaded = []

    class Logger:
        @staticmethod
        def log_error(message: str) -> None:
            del message

    module.pb_utils.Logger = Logger
    module.pb_utils.unload_model = unloaded.append
    manager = module.ManagedSGLang(config, "sglang_runtime")
    manager._healthy = lambda: engine_config.read_text() == "ready"
    manager._warmup = lambda: None

    manager.start()
    deadline = time.monotonic() + 3
    while not unloaded and time.monotonic() < deadline:
        time.sleep(0.05)

    assert unloaded == ["sglang_mis_rpc", "sglang_runtime"]
    manager.stop()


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
