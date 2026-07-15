from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit


LINK = re.compile(r"(?<!!)\[[^\]]+\]\(([^)]+)\)")
EXTERNAL_SCHEMES = {"http", "https", "mailto"}


def local_link_errors(root: Path) -> list[str]:
    errors = []
    for markdown in sorted(root.rglob("*.md")):
        text = markdown.read_text(encoding="utf-8")
        for match in LINK.finditer(text):
            raw_target = match.group(1).strip().strip("<>")
            if not raw_target or raw_target.startswith("#"):
                continue
            parsed = urlsplit(raw_target)
            if parsed.scheme in EXTERNAL_SCHEMES:
                continue
            if parsed.scheme or parsed.netloc:
                errors.append(
                    f"{markdown.relative_to(root)}: unsupported link {raw_target}"
                )
                continue
            target = (markdown.parent / unquote(parsed.path)).resolve()
            try:
                target.relative_to(root)
            except ValueError:
                errors.append(
                    f"{markdown.relative_to(root)}: link escapes repository: {raw_target}"
                )
                continue
            if not target.exists():
                line = text.count("\n", 0, match.start()) + 1
                errors.append(
                    f"{markdown.relative_to(root)}:{line}: missing target {raw_target}"
                )
    return errors


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    errors = local_link_errors(root)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        raise SystemExit(1)
    print("All local Markdown links resolve.")


if __name__ == "__main__":
    main()
