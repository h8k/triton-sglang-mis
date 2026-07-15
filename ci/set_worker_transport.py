#!/usr/bin/env python3
"""Set the explicit worker transport in a Triton model config."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("transport", choices=("pickle", "memfd"))
    args = parser.parse_args()

    source = args.config.read_text()
    pattern = re.compile(
        r'(key:\s*"WORKER_TRANSPORT"\s*\n\s*value:\s*\{\s*string_value:\s*")'
        r'(?:pickle|memfd)("\s*\})'
    )
    updated, count = pattern.subn(rf"\g<1>{args.transport}\g<2>", source)
    if count != 1:
        raise SystemExit(
            f"expected exactly one WORKER_TRANSPORT parameter, found {count}"
        )
    args.config.write_text(updated)


if __name__ == "__main__":
    main()
