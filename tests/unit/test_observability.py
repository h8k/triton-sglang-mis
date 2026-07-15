from __future__ import annotations

from common import observability


def test_containerized_triton_cuda_context_is_not_a_worker_leak(monkeypatch) -> None:
    monkeypatch.setattr(
        observability,
        "gpu_processes",
        lambda: [{"pid": 310599, "memory_mib": 490}],
    )

    assert observability.assert_gpu_workers_reaped(1202) == [
        {"pid": 310599, "memory_mib": 490}
    ]
