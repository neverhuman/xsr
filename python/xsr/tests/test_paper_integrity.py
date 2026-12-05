"""Publication integrity tests for docs/xsr-whitepaper.pdf and SHA-256-pinned benchmark data."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PAPER_DIR = REPO_ROOT / "docs" / "paper"
DATA_DIR = PAPER_DIR / "data"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
PDF_PATH = REPO_ROOT / "docs" / "xsr-whitepaper.pdf"


def test_whitepaper_pdf_exists_and_is_valid() -> None:
    assert PDF_PATH.is_file(), f"Missing compiled white paper: {PDF_PATH}"
    data = PDF_PATH.read_bytes()
    assert data[:5] == b"%PDF-", "docs/xsr-whitepaper.pdf is not a valid PDF"
    assert len(data) > 50_000, f"White paper PDF suspiciously small: {len(data)} bytes"


def test_manifest_sha256_digests_match_disk() -> None:
    manifest = DATA_DIR / "MANIFEST.txt"
    assert manifest.is_file(), "Missing docs/paper/data/MANIFEST.txt"
    checked = 0
    for line in manifest.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        assert len(parts) == 2, f"Malformed MANIFEST line: {line}"
        expected_hash, rel_path = parts
        target = DATA_DIR / rel_path.strip()
        assert target.is_file(), f"Manifest-referenced receipt missing: {rel_path}"
        actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"SHA-256 mismatch for {rel_path}"
        checked += 1
    assert checked >= 50, f"Expected >= 50 SHA-256 receipts in MANIFEST.txt, found {checked}"


def test_metrics_tex_has_no_placeholders_or_na() -> None:
    metrics_path = DATA_DIR / "metrics.tex"
    assert metrics_path.is_file(), "Missing docs/paper/data/metrics.tex"
    text = metrics_path.read_text()
    macros = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", text)
    assert len(macros) >= 70, f"Expected >= 70 metrics macros, found {len(macros)}"
    for name, val in macros:
        assert val.strip() != "", f"Empty macro value for \\{name}"
        assert "??" not in val, f"Placeholder '??' found in \\{name}"
        assert "N/A" not in val, f"'N/A' found in \\{name}"


def test_sections_contain_no_unresolved_placeholders() -> None:
    sections_dir = PAPER_DIR / "sections"
    tex_files = sorted(sections_dir.glob("*.tex"))
    assert len(tex_files) >= 10
    for tf in tex_files:
        if tf.name == "fallbacks.tex":
            continue
        content = tf.read_text()
        assert "??" not in content, f"Unresolved '??' in {tf.name}"
        assert "\\PH{" not in content, f"Unresolved \\PH{{}} placeholder in {tf.name}"


def test_readme_benchmark_svgs_exist_and_are_valid() -> None:
    for name in ("benchmark_pareto_ttfa_wer.svg", "benchmark_ttfa_breakdown.svg"):
        p = ASSETS_DIR / name
        assert p.is_file(), f"Missing README SVG: {p}"
        txt = p.read_text()
        assert txt.lstrip().startswith("<svg "), f"{name} does not start with <svg"
        assert "</svg>" in txt, f"{name} missing closing </svg>"
