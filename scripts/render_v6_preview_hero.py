#!/usr/bin/env python3
"""Preview hero from the compiled /v3 leaderboard.

Draws no XSR point. The 1-core axis keeps only rows whose cleaned
speed_host_cpu_model contains 3995WX. Apple M4 Max, GPU, and rows with
no recorded speed stay in the leaderboard and off that axis. Does not
pass --allow-mixed-speed-hosts or --include-crossfit-sentinel.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import plot_v6_hero as hero  # noqa: E402

CSV = ROOT / "benchmarks/v6/summary/leaderboard_v6_superloss.csv"
JSON = ROOT / "benchmarks/v6/summary/leaderboard_v6_superloss.json"
PNG = ROOT / "docs/images/xsr_v6_hero_superloss_vs_speed.png"
PDF = ROOT / "docs/paper/figures/v6_hero_superloss_speed.pdf"
LABEL = "benchmarks/v6/summary/leaderboard_v6_superloss.csv (CPU axis: 3995WX only)"


def rows_for_3995wx_axis() -> list[dict]:
    kept = []
    for row in hero.load_leaderboard_csv(CSV):
        host = hero._clean_host(row.get("speed_host_cpu_model") or "")
        on_cpu = hero.is_one_core_cpu(row) and row.get("x") is not None
        if on_cpu and "3995WX" not in host:
            continue
        kept.append(row)
    return kept


def main() -> int:
    rows = rows_for_3995wx_axis()
    prov = hero.load_provenance(JSON)
    for theme, out in (("dark", PNG), ("light", PDF)):
        audit = hero.render_hero(
            rows,
            theme,
            out,
            dpi=300,
            csv_label=LABEL,
            allow_preview_fallback=True,
            provenance=prov,
            include_crossfit_sentinel=False,
            allow_mixed_speed_hosts=False,
        )
        drawn = audit["drawn"]
        if drawn["xsr"] or audit.get("sentinel_plotted") or audit.get("mixed_speed_hosts"):
            raise SystemExit(f"preview hero failed its own gate: {theme}")
        if audit.get("speed_host_models") != ["AMD Ryzen Threadripper PRO 3995WX (Zen 2)"]:
            raise SystemExit(f"preview hero speed host is not 3995WX-only: {audit.get('speed_host_models')}")
        print(f"[render_v6_preview_hero] {theme} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
