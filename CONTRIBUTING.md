# Contributing

Thanks for contributing. This project intentionally keeps its public serving
contract small, explicit, and reproducible.

## Before opening a change

- Use Python 3.12.
- Read the [architecture](docs/architecture.md) and
  [development guide](docs/development.md).
- Open an issue before changing tensor names, embedding width, response shape,
  retry semantics, or supported image versions.
- Never include model weights, production data, credentials, host addresses,
  or proprietary checkpoints in a pull request.

## Setup and checks

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements/cpu.txt
PATH="$PWD/.venv/bin:$PATH" make check
```

If the change touches `deploy/common`, the Triton proxy, or the binary
wire protocol, also run on a Linux Docker host:

```bash
.venv/bin/python -m pip install -r requirements/triton-cpu.txt
PATH="$PWD/.venv/bin:$PATH" make test-triton-cpu
```

GPU behavior changes require the relevant functional, lifecycle, accuracy,
and fault evidence described in the development guide.

## Pull request expectations

- Keep one logical change per pull request.
- Explain user-visible and operational behavior, not only implementation.
- Add tests for success, expected failure, and recovery paths.
- Preserve backward compatibility or document migration steps.
- Record exact environments for benchmark claims.
- Keep generated artifacts out of Git.

By submitting a contribution, you agree that it is provided under this
repository's Apache License, Version 2.0.
