# Benchmark records

The files in this directory are host-specific measurements, not CI thresholds
or performance guarantees. Each report should identify the image digests,
hardware, model, request distribution, warmup, concurrency, and class count.

The reports dated 2026-07-12 were collected with the public sample's previous
two-class head. They are retained as historical evidence and are not directly
comparable to the current three-class contract documented in
[Class-score contract](../class-score-contract.md).

Current three-class validation:

- [AWS G6e managed runtime and proxy-pool validation — 2026-07-15](aws-g6e-python-model-managed-proxy-pool-2026-07-15.md)
- [AWS G6e Python-model-managed validation — 2026-07-15](aws-g6e-python-model-managed-2026-07-15.md)
  (initial single-instance controller/data-path implementation; retained as a
  baseline)
