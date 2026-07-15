from __future__ import annotations

import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DIAGNOSTIC_REPOSITORY = PROJECT_ROOT / "diagnostics" / "model_repository"


@contextmanager
def temporary_diagnostic_model(
    model_repository: Path | None, model_name: str
) -> Iterator[Path]:
    if model_repository is None:
        raise RuntimeError("This test requires --model-repository")
    source = DIAGNOSTIC_REPOSITORY / model_name
    if not source.is_dir():
        raise FileNotFoundError(source)
    destination = model_repository / model_name
    created = not destination.exists()
    if created:
        shutil.copytree(source, destination)
        version_dir = destination / "1"
        adapter = version_dir / "adapter.py"
        config_text = (destination / "config.pbtxt").read_text()
        if (
            'backend: "sglang"' in config_text
            and version_dir.is_dir()
            and not adapter.exists()
        ):
            shutil.copy2(
                PROJECT_ROOT / "model_repository" / "sglang_mis" / "1" / "adapter.py",
                adapter,
            )
    try:
        yield destination
    finally:
        if created:
            shutil.rmtree(destination, ignore_errors=True)
