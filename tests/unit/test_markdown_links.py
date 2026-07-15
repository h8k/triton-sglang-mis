from __future__ import annotations

from pathlib import Path

from ci.check_markdown_links import local_link_errors


def test_markdown_link_check_accepts_local_external_and_anchor_links(
    tmp_path: Path,
) -> None:
    (tmp_path / "guide.md").write_text("# Guide\n")
    (tmp_path / "README.md").write_text(
        "[guide](guide.md) [section](#section) [web](https://example.com)\n"
    )

    assert local_link_errors(tmp_path) == []


def test_markdown_link_check_reports_missing_and_escaping_targets(
    tmp_path: Path,
) -> None:
    (tmp_path / "README.md").write_text(
        "[missing](missing.md) [escape](../outside.md)\n"
    )

    errors = local_link_errors(tmp_path)
    assert any("missing target missing.md" in error for error in errors)
    assert any("link escapes repository" in error for error in errors)
