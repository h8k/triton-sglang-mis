from __future__ import annotations

from pathlib import Path

import pytest

from common.config import TestSettings


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("sglang-backend")
    group.addoption("--run-integration", action="store_true")
    group.addoption("--fault-injection", action="store_true")
    group.addoption("--url", default="localhost:18000")
    group.addoption("--grpc-url", default="localhost:18001")
    group.addoption("--metrics-url", default="http://localhost:18002/metrics")
    group.addoption("--model", default="sglang_mis")
    group.addoption("--model-repository", type=Path)
    group.addoption("--server-log", type=Path)
    group.addoption("--triton-pid", type=int)
    group.addoption("--timeout", type=float, default=120.0)
    group.addoption("--settle-seconds", type=float, default=6.0)
    group.addoption("--cycles", type=int, default=3)
    group.addoption("--items", type=int, default=300)
    group.addoption("--concurrency", type=int, default=8)
    group.addoption("--inflight-items", type=int, default=1200)
    group.addoption("--worker-crash-items", type=int, default=8000)
    group.addoption("--soak-seconds", type=float, default=0)
    group.addoption("--keep-model-loaded", action="store_true")
    group.addoption("--golden-file", type=Path)
    group.addoption("--score-rtol", type=float, default=1e-4)
    group.addoption("--score-atol", type=float, default=1e-5)


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    integration_skip = pytest.mark.skip(reason="requires --run-integration")
    fault_skip = pytest.mark.skip(reason="requires --fault-injection")
    for item in items:
        if "integration" in item.keywords and not config.getoption("--run-integration"):
            item.add_marker(integration_skip)
        if "fault" in item.keywords and not config.getoption("--fault-injection"):
            item.add_marker(fault_skip)


@pytest.fixture(scope="session")
def settings(pytestconfig: pytest.Config) -> TestSettings:
    return TestSettings(
        url=pytestconfig.getoption("--url"),
        grpc_url=pytestconfig.getoption("--grpc-url"),
        metrics_url=pytestconfig.getoption("--metrics-url"),
        model=pytestconfig.getoption("--model"),
        model_repository=pytestconfig.getoption("--model-repository"),
        server_log=pytestconfig.getoption("--server-log"),
        triton_pid=pytestconfig.getoption("--triton-pid"),
        timeout=pytestconfig.getoption("--timeout"),
        settle_seconds=pytestconfig.getoption("--settle-seconds"),
        cycles=pytestconfig.getoption("--cycles"),
        items=pytestconfig.getoption("--items"),
        concurrency=pytestconfig.getoption("--concurrency"),
        inflight_items=pytestconfig.getoption("--inflight-items"),
        worker_crash_items=pytestconfig.getoption("--worker-crash-items"),
        soak_seconds=pytestconfig.getoption("--soak-seconds"),
        keep_model_loaded=pytestconfig.getoption("--keep-model-loaded"),
        golden_file=pytestconfig.getoption("--golden-file"),
        score_rtol=pytestconfig.getoption("--score-rtol"),
        score_atol=pytestconfig.getoption("--score-atol"),
    )


@pytest.fixture(scope="session")
def triton_client(settings: TestSettings):
    import tritonclient.http as httpclient

    from common.triton import load_model

    with httpclient.InferenceServerClient(url=settings.url) as client:
        if not client.is_server_live():
            pytest.fail("Triton server is not live")
        yield client
        if settings.keep_model_loaded and client.is_server_live():
            load_model(client, settings.model, settings.timeout)


@pytest.fixture
def ready_model(triton_client, settings: TestSettings) -> str:
    from common.triton import load_model

    load_model(triton_client, settings.model, settings.timeout)
    return settings.model
