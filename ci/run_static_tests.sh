#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "${PROJECT_ROOT}"

python3 -m compileall -q \
  deploy/common deploy/single_container model_repository \
  rpc_model_repository rpc_transport \
  client.py ci/benchmark_direct_rpc.py ci/benchmark_mixed_items.py \
  tests diagnostics
python3 ci/check_markdown_links.py
python3 -m pytest -q tests/unit
