from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TestSettings:
    __test__ = False

    url: str
    grpc_url: str
    metrics_url: str
    model: str
    model_repository: Path | None
    server_log: Path | None
    triton_pid: int | None
    timeout: float
    settle_seconds: float
    cycles: int
    items: int
    concurrency: int
    inflight_items: int
    worker_crash_items: int
    soak_seconds: float
    keep_model_loaded: bool
    golden_file: Path | None
    score_rtol: float
    score_atol: float
