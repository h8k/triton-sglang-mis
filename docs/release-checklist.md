# Public release checklist

This checklist separates checks that can run on ordinary CPU CI from checks
that require a GPU, repository administration, or owner/legal review.

## Automated CPU gate

- [ ] `make check` passes on Python 3.12.
- [ ] `make test-triton-cpu` passes on a clean Linux Docker host.
- [ ] Standalone Compose configuration renders successfully.
- [ ] All local Markdown links resolve.
- [ ] The tracked tree contains no credentials, private keys, host addresses,
      model artifacts, caches, logs, or benchmark output dumps.
- [ ] Pinned image tags and digests match the documented compatibility matrix.

## GPU gate

- [ ] Functional, metadata, metrics, cancellation, lifecycle, and fault suites
      pass on the declared GPU class.
- [ ] Accuracy is checked against the intended checkpoint and golden data.
- [ ] Mixed-shape warmup covers the production item-count distribution.
- [ ] A production-duration concurrency/RSS soak completes without growth,
      deadlock, segfault, or leaked worker process.
- [ ] Graceful shutdown reaches zero live models before the exit timeout.
- [ ] OOM, scheduler death, and SGLang container restart recovery are tested.

## Repository administration

- [ ] CodeQL is enabled after the repository becomes public and its initial
      scan has no unresolved high-severity finding.
- [ ] GitHub private vulnerability reporting is enabled.
- [ ] Branch protection requires the quality and standalone Triton checks.
- [ ] GPU workflow secrets are unavailable to untrusted fork pull requests.
- [ ] RunPod/AWS spend limits and orphan-resource cleanup alerts are enabled.
- [ ] Issue labels, maintainers, and response expectations are defined.
- [ ] The `sglang_backend` dependency is public or the private dependency is
      clearly documented as optional.

## Legal and provenance review

- [ ] The repository owner confirms that `LICENSE` and `NOTICE` copyright and
      attribution text match the provenance of every copied or modified file.
- [ ] SGLang, Triton, model, and container-image licenses permit the intended
      distribution and use.
- [ ] Model weights are not committed, mirrored, or implied to be licensed by
      this repository.
- [ ] Benchmark reports contain no customer data or infrastructure secrets.
- [ ] The project name and documentation do not imply endorsement by NVIDIA,
      SGLang, model authors, or cloud providers.

Do not treat this engineering checklist as legal advice. The repository owner
must complete the licensing and attribution review before a public release.
