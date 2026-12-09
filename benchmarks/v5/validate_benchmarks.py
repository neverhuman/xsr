#!/usr/bin/env python3
"""Fail-closed validator & compiler for XSR v5.0.0 standardized TTS benchmarks (`benchmarks/v5/`).

Validates every `benchmarks/v5/engines/*.json` against `tts_benchmark_entry.v5.schema.json`
(with built-in pure-stdlib validation + optional jsonschema Draft202012Validator), enforces
physical sanity checks (finite numbers, conditional `tier_b_studio_fullband`, real-human floor),
and compiles canonical downstream files:
  - `benchmarks/v5/summary/leaderboard_v5_superloss.json`
  - `benchmarks/v5/summary/leaderboard_v5_superloss.csv`
  - `benchmarks/v5/summary/leaderboard_v5_superloss.md`
  - `docs/paper/data/v5_superloss_table.tex`
  - `docs/paper/data/v5_superloss_macros.tex`
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
V5_DIR = REPO_ROOT / "benchmarks" / "v5"
SCHEMA_PATH = V5_DIR / "schema" / "tts_benchmark_entry.v5.schema.json"
ENGINES_DIR = V5_DIR / "engines"
SUMMARY_DIR = V5_DIR / "summary"
PAPER_DATA_DIR = REPO_ROOT / "docs" / "paper" / "data"

VALID_CATEGORIES = {"real_human", "xsr", "oss_cpu", "oss_gpu"}
VALID_HW = {"ground_truth", "cpu_1core", "gpu_cuda", "gpu_metal"}
ENGINE_ID_RE = re.compile(r"^[a-z0-9_]+$")
SHA256_RE = re.compile(r"^[a-f0-9]{64}$")


def _check_finite(obj: Any, path: str, errors: list[str]) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            errors.append(f"{path}: non-finite float {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{path}.{k}", errors)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_finite(v, f"{path}[{i}]", errors)


def validate_entry(data: dict[str, Any], filename: str, schema: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    _check_finite(data, filename, errs)

    try:
        import jsonschema  # type: ignore
        v = jsonschema.Draft202012Validator(schema)
        for e in sorted(v.iter_errors(data), key=str):
            loc = ".".join(str(p) for p in e.path) or "<root>"
            errs.append(f"{filename}:{loc}: {e.message}")
    except ImportError:
        # Strict stdlib fallback validator
        req_top = set(schema["required"])
        all_top = set(schema["properties"].keys())
        missing = req_top - set(data.keys())
        extra = set(data.keys()) - all_top
        if missing:
            errs.append(f"{filename}: missing top keys {sorted(missing)}")
        if extra:
            errs.append(f"{filename}: unexpected top keys {sorted(extra)}")
        if data.get("schema_version") != "xsr.tts_benchmark_entry/v5":
            errs.append(f"{filename}: invalid schema_version={data.get('schema_version')!r}")
        eid = data.get("engine_id", "")
        if not isinstance(eid, str) or not ENGINE_ID_RE.match(eid):
            errs.append(f"{filename}: invalid engine_id={eid!r}")
        if data.get("category") not in VALID_CATEGORIES:
            errs.append(f"{filename}: invalid category={data.get('category')!r}")
        perf = data.get("performance", {})
        if perf.get("hardware_class") not in VALID_HW:
            errs.append(f"{filename}: invalid hardware_class={perf.get('hardware_class')!r}")
        prov = data.get("provenance", {})
        if not SHA256_RE.match(str(prov.get("wav_manifest_sha256", ""))):
            errs.append(f"{filename}: invalid wav_manifest_sha256")

    # Cross-field semantic checks
    eid = data.get("engine_id", "")
    if filename != f"{eid}.json":
        errs.append(f"{filename}: filename must equal '<engine_id>.json' (expected {eid}.json)")

    af = data.get("audio_format", {})
    sr = af.get("native_sr_hz", 0)
    sl = data.get("v5_super_loss", {})
    tb = sl.get("tier_b_studio_fullband")
    if isinstance(sr, int) and sr < 44100 and tb is not None:
        errs.append(f"{filename}: tier_b_studio_fullband MUST be null when native_sr_hz ({sr}) < 44100")

    ta = sl.get("tier_a_common_band_4_8k", {})
    for k in ("tile_8pc_10ms_pct", "max_tile_8pc_hop_sweep_pct"):
        val = ta.get(k)
        if isinstance(val, (int, float)) and not (0.0 <= val <= 100.0):
            errs.append(f"{filename}: {k}={val} out of [0, 100]")

    return errs


def _fmt(v: Any, spec: str = ".2f", na: str = "--") -> str:
    if v is None:
        return na
    try:
        return format(float(v), spec)
    except (TypeError, ValueError):
        return na


def _tex_escape(s: str) -> str:
    return (
        s.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def _macro_name(engine_id: str) -> str:
    parts = [p.capitalize() for p in engine_id.split("_") if p]
    out = "".join(parts)
    # LaTeX macro names cannot contain digits -> map 0..9 to letters A..J
    trans = str.maketrans("0123456789", "ABCDEFGHIJ")
    return "VFive" + out.translate(trans)


# Deterministic hardware power & self-hosted cloud inference cost model
# (Matches XSR v4 white-paper power profiles; 950 chars/min = 15.8333 chars/s => 1M chars = 17.54386 audio-hrs)
AUDIO_HRS_PER_1M_CHARS = 1_000_000.0 / (950.0 * 60.0)


def derive_economics(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Compute deterministic speed -> duty/power/energy/battery/cloud-cost economics."""
    p = entry["performance"]
    hw = p["hardware_class"]
    host = str(p.get("host_device", ""))
    rtfx = p.get("rtfx_med")
    if hw == "ground_truth" or rtfx is None or float(rtfx) <= 0.0:
        return None
    r = float(rtfx)
    hl = host.lower()
    if hw == "gpu_cuda":
        pwr_w = 190.0 if "4090" in hl else 210.0
        inst, hr_usd, is_mobile = "AWS g5.xlarge (1 GPU)", 1.006, False
    elif hw == "gpu_metal":
        pwr_w = 28.0
        inst, hr_usd, is_mobile = "Apple Silicon Metal GPU", 0.650, True
    else:  # cpu_1core
        if "m3" in hl:
            pwr_w, inst, hr_usd, is_mobile = 5.5, "AWS c7g.large (1 ARM vCPU)", 0.0363, True
        elif "m4" in hl or "apple" in hl:
            pwr_w, inst, hr_usd, is_mobile = 4.5, "AWS c7g.large (1 ARM vCPU)", 0.0363, True
        else:
            pwr_w, inst, hr_usd, is_mobile = 10.0, "AWS c7i.large (1 x86 vCPU)", 0.0445, True

    duty_pct = 100.0 / r
    power_mw = (pwr_w * 1000.0) / r
    batt_hrs = (70_000.0 / power_mw) if (is_mobile and power_mw > 0.0) else None
    cost_1m = (AUDIO_HRS_PER_1M_CHARS / r) * hr_usd
    cost_1k_hrs = (1000.0 / r) * hr_usd
    return {
        "active_duty_pct": round(duty_pct, 3),
        "active_power_profile_w": pwr_w,
        "continuous_1x_rt_power_mw": round(power_mw, 2),
        "energy_mj_per_audio_sec": round(power_mw, 2),
        "est_70wh_battery_hours": round(batt_hrs, 1) if batt_hrs is not None else None,
        "cloud_instance_type": inst,
        "cloud_hourly_usd": hr_usd,
        "cost_usd_per_1m_chars": round(cost_1m, 4),
        "cost_usd_per_1000_audio_hrs": round(cost_1k_hrs, 2),
    }


def compile_outputs(entries: list[dict[str, Any]]) -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Sort: real_human first, then ascending composite v5 Super-Loss
    def _sort_key(e: dict[str, Any]) -> tuple[int, float]:
        is_human = 0 if e["category"] == "real_human" else 1
        return (is_human, float(e["v5_super_loss"]["composite_score"]))

    ordered = sorted(entries, key=_sort_key)
    enriched: list[dict[str, Any]] = []
    for e in ordered:
        ec = dict(e)
        ec["economics"] = e.get("economics") or derive_economics(e)
        enriched.append(ec)

    # 1. Master JSON index
    master = {
        "schema_version": "xsr.tts_benchmark_leaderboard/v5",
        "compiled_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_entries": len(enriched),
        "formula_version": "xsr.hpl_v5_superloss/v1",
        "economics_model": {
            "chars_per_min": 950,
            "audio_hrs_per_1m_chars": round(AUDIO_HRS_PER_1M_CHARS, 4),
            "commercial_api_refs_usd_per_1m_chars": {
                "openai_tts_1": 15.0,
                "elevenlabs_scale_to_creator": [165.0, 300.0],
            },
        },
        "entries": enriched,
    }
    (SUMMARY_DIR / "leaderboard_v5_superloss.json").write_text(
        json.dumps(master, indent=2) + "\n", encoding="utf-8"
    )

    # 2. Flat CSV
    csv_cols = [
        "engine_id", "display_name", "category", "native_sr_hz", "n_utts",
        "hardware_class", "host_device", "rtfx_med", "true_ttfa_ms_med", "peak_rss_mb", "artifact_mb",
        "active_duty_pct", "continuous_1x_rt_power_mw", "energy_mj_per_audio_sec",
        "est_70wh_battery_hours", "cost_usd_per_1m_chars", "cost_usd_per_1000_audio_hrs",
        "v5_super_loss", "clock_s_10ms", "max_clock_s_hop_sweep", "worst_clock_hop_ms",
        "env_100hz_db", "max_env_prom_db_60_250hz", "peak_env_freq_hz",
        "tile_8pc_10ms_pct", "max_tile_8pc_hop_sweep_pct",
        "fric_erb_dist", "tract_slope_dist", "gci_r_med", "pause_grid_db",
        "tile_8pc_8_12k_pct", "tile_8pc_12_16k_pct", "jpc_frozen_p_human_mean",
        "utmos22_mean", "utmos22_median", "wer_pct",
    ]
    with open(SUMMARY_DIR / "leaderboard_v5_superloss.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for e in enriched:
            p = e["performance"]
            econ = e.get("economics") or {}
            ta = e["v5_super_loss"]["tier_a_common_band_4_8k"]
            tb = e["v5_super_loss"]["tier_b_studio_fullband"] or {}
            pc = e["perceptual"]
            w.writerow({
                "engine_id": e["engine_id"],
                "display_name": e["display_name"],
                "category": e["category"],
                "native_sr_hz": e["audio_format"]["native_sr_hz"],
                "n_utts": e["audio_format"]["n_utts"],
                "hardware_class": p["hardware_class"],
                "host_device": p["host_device"],
                "rtfx_med": p["rtfx_med"],
                "true_ttfa_ms_med": p["true_ttfa_ms_med"],
                "peak_rss_mb": p["peak_rss_mb"],
                "artifact_mb": p["artifact_mb"],
                "active_duty_pct": econ.get("active_duty_pct"),
                "continuous_1x_rt_power_mw": econ.get("continuous_1x_rt_power_mw"),
                "energy_mj_per_audio_sec": econ.get("energy_mj_per_audio_sec"),
                "est_70wh_battery_hours": econ.get("est_70wh_battery_hours"),
                "cost_usd_per_1m_chars": econ.get("cost_usd_per_1m_chars"),
                "cost_usd_per_1000_audio_hrs": econ.get("cost_usd_per_1000_audio_hrs"),
                "v5_super_loss": e["v5_super_loss"]["composite_score"],
                "clock_s_10ms": ta["clock_s_10ms"],
                "max_clock_s_hop_sweep": ta["max_clock_s_hop_sweep"],
                "worst_clock_hop_ms": ta["worst_clock_hop_ms"],
                "env_100hz_db": ta["env_100hz_db"],
                "max_env_prom_db_60_250hz": ta["max_env_prom_db_60_250hz"],
                "peak_env_freq_hz": ta["peak_env_freq_hz"],
                "tile_8pc_10ms_pct": ta["tile_8pc_10ms_pct"],
                "max_tile_8pc_hop_sweep_pct": ta["max_tile_8pc_hop_sweep_pct"],
                "fric_erb_dist": ta["fric_erb_dist"],
                "tract_slope_dist": ta["tract_slope_dist"],
                "gci_r_med": ta["gci_r_med"],
                "pause_grid_db": ta["pause_grid_db"],
                "tile_8pc_8_12k_pct": tb.get("tile_8pc_8_12k_pct"),
                "tile_8pc_12_16k_pct": tb.get("tile_8pc_12_16k_pct"),
                "jpc_frozen_p_human_mean": tb.get("jpc_frozen_p_human_mean"),
                "utmos22_mean": pc["utmos22_mean"],
                "utmos22_median": pc["utmos22_median"],
                "wer_pct": pc["wer_pct"],
            })

    # 3. Markdown Leaderboard Table
    md_lines = [
        "# XSR v5.0.0 Cross-Engine `v5 Super-Loss`, Speed, Power & Cloud Cost Leaderboard",
        "",
        f"_Auto-compiled from `benchmarks/v5/engines/*.json` ({len(enriched)} systems, schema `xsr.tts_benchmark_entry/v5`). Lower `v5 Super-Loss` = closer to real human speech; power = continuous `1× RT` active draw (`mW` = `mJ/audio-s`); cloud cost = self-hosted on-demand `$/1M chars` at `950 chars/min`._",
        "",
        "| System | Category | SR | RTFx ↑ | True TTFA ↓ | Power (1× RT) ↓ | Cloud $/1M Chars ↓ | v5 Super-Loss ↓ | Max Env Clock ↓ | Max 8-PC ↓ | UTMOS22 ↑ | WER ↓ | JPC-Frozen ↑ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in enriched:
        p = e["performance"]
        econ = e.get("economics") or {}
        ta = e["v5_super_loss"]["tier_a_common_band_4_8k"]
        tb = e["v5_super_loss"]["tier_b_studio_fullband"]
        pc = e["perceptual"]
        sr_khz = f"{e['audio_format']['native_sr_hz'] / 1000:.1f} kHz".replace(".0 ", " ")
        rtfx_s = f"{_fmt(p['rtfx_med'], '.1f')}x" if p["rtfx_med"] is not None else "—"
        ttfa_s = f"{_fmt(p['true_ttfa_ms_med'], '.1f')} ms" if p["true_ttfa_ms_med"] is not None else "—"
        pwr_v = econ.get("continuous_1x_rt_power_mw")
        pwr_s = (f"{pwr_v/1000.0:.2f} W" if pwr_v >= 1000.0 else f"{pwr_v:.0f} mW") if pwr_v is not None else "—"
        cost_v = econ.get("cost_usd_per_1m_chars")
        cost_s = (f"${cost_v:.4f}" if cost_v < 0.1 else f"${cost_v:.2f}") if cost_v is not None else "—"
        jpc_s = _fmt(tb["jpc_frozen_p_human_mean"], ".3f") if (tb and tb.get("jpc_frozen_p_human_mean") is not None) else "—"
        wer_s = f"{_fmt(pc['wer_pct'], '.2f')}%" if pc["wer_pct"] is not None else "—"
        name = f"**{e['display_name']}**" if e["engine_id"].startswith(("xsr_v5", "real_human")) else e["display_name"]
        md_lines.append(
            f"| {name} | `{e['category']}` | {sr_khz} | {rtfx_s} | {ttfa_s} | {pwr_s} | {cost_s} | "
            f"**{_fmt(e['v5_super_loss']['composite_score'], '.3f')}** | "
            f"+{_fmt(ta['max_env_prom_db_60_250hz'], '.2f')} dB | "
            f"{_fmt(ta['max_tile_8pc_hop_sweep_pct'], '.1f')}% | "
            f"{_fmt(pc['utmos22_mean'], '.3f')} | {wer_s} | {jpc_s} |"
        )
    (SUMMARY_DIR / "leaderboard_v5_superloss.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 4. LaTeX Tables & Macros for docs/paper/
    tex_rows = [
        "% Auto-generated by benchmarks/v5/validate_benchmarks.py — DO NOT EDIT BY HAND",
        r"\begin{tabular}{@{}l r r r r r r r r@{}}",
        r"\toprule",
        r"\textbf{System} & \textbf{SR} & \textbf{RTFx$\uparrow$} & \textbf{Power$\downarrow$} & \textbf{\$/1M ch$\downarrow$} & \textbf{v5 Loss$\downarrow$} & \textbf{Max Clock$\downarrow$} & \textbf{8-PC$\downarrow$} & \textbf{UTMOS$\uparrow$} \\",
        r"\midrule",
    ]
    econ_rows = [
        "% Auto-generated by benchmarks/v5/validate_benchmarks.py — DO NOT EDIT BY HAND",
        r"\begin{tabular}{@{}l l r r r r r r@{}}",
        r"\toprule",
        r"\textbf{System} & \textbf{Hardware} & \textbf{RTFx$\uparrow$} & \textbf{TTFA$\downarrow$} & \textbf{Duty$\downarrow$} & \textbf{Power$\downarrow$} & \textbf{70\,Wh Batt$\uparrow$} & \textbf{\$/1M ch$\downarrow$} \\",
        r"\midrule",
    ]
    macro_lines = [
        "% Auto-generated by benchmarks/v5/validate_benchmarks.py — DO NOT EDIT BY HAND",
        f"\\newcommand{{\\VFiveBenchCount}}{{{len(enriched)}}}",
    ]
    for e in enriched:
        p = e["performance"]
        econ = e.get("economics") or {}
        ta = e["v5_super_loss"]["tier_a_common_band_4_8k"]
        pc = e["perceptual"]
        sr_k = f"{e['audio_format']['native_sr_hz'] / 1000:.0f}\\,kHz"
        rtfx = f"{p['rtfx_med']:.1f}\\x" if p["rtfx_med"] is not None else "---"
        ttfa = f"{p['true_ttfa_ms_med']:.1f}\\,ms" if p["true_ttfa_ms_med"] is not None else "---"
        utmos = _fmt(pc["utmos22_mean"], ".2f", "---")
        pwr_v = econ.get("continuous_1x_rt_power_mw")
        pwr_tex = (f"{pwr_v/1000.0:.2f}\\,W" if pwr_v >= 1000.0 else f"{pwr_v:.0f}\\,mW") if pwr_v is not None else "---"
        cost_v = econ.get("cost_usd_per_1m_chars")
        cost_tex = (f"\\${cost_v:.4f}" if cost_v < 0.1 else f"\\${cost_v:.2f}") if cost_v is not None else "---"
        disp = _tex_escape(e["display_name"])
        if e["engine_id"].startswith("xsr_v5"):
            disp = f"\\textbf{{{disp}}}"
        tex_rows.append(
            f"{disp} & {sr_k} & {rtfx} & {pwr_tex} & {cost_tex} & {e['v5_super_loss']['composite_score']:.3f} & "
            f"+{ta['max_env_prom_db_60_250hz']:.1f}\\,dB & {ta['max_tile_8pc_hop_sweep_pct']:.1f}\\% & {utmos} \\\\"
        )
        if econ:
            hw_short = "1c ARM" if ("m3" in p["host_device"].lower() or "m4" in p["host_device"].lower()) else ("RTX GPU" if p["hardware_class"] == "gpu_cuda" else ("Metal GPU" if p["hardware_class"] == "gpu_metal" else "1c x86"))
            duty_tex = f"{econ['active_duty_pct']:.2f}\\%" if econ["active_duty_pct"] < 100.0 else f"{econ['active_duty_pct']:.0f}\\%"
            batt_tex = f"{econ['est_70wh_battery_hours']:.0f}\\,h" if econ.get("est_70wh_battery_hours") is not None else "---"
            econ_rows.append(
                f"{disp} & {hw_short} & {rtfx} & {ttfa} & {duty_tex} & {pwr_tex} & {batt_tex} & {cost_tex} \\\\"
            )
        m = _macro_name(e["engine_id"])
        macro_lines.append(f"\\newcommand{{\\{m}SuperLoss}}{{{e['v5_super_loss']['composite_score']:.3f}}}")
        macro_lines.append(f"\\newcommand{{\\{m}MaxClockDb}}{{{ta['max_env_prom_db_60_250hz']:.2f}}}")
        macro_lines.append(f"\\newcommand{{\\{m}TileEightPc}}{{{ta['max_tile_8pc_hop_sweep_pct']:.1f}}}")
        if pc["utmos22_mean"] is not None:
            macro_lines.append(f"\\newcommand{{\\{m}Utmos}}{{{pc['utmos22_mean']:.2f}}}")
        if p["rtfx_med"] is not None:
            macro_lines.append(f"\\newcommand{{\\{m}Rtfx}}{{{p['rtfx_med']:.1f}}}")
        if pwr_v is not None:
            macro_lines.append(f"\\newcommand{{\\{m}PowerMw}}{{{pwr_v:.1f}}}")
        if cost_v is not None:
            macro_lines.append(f"\\newcommand{{\\{m}CostOneM}}{{{cost_v:.4f}}}")
    tex_rows.extend([r"\bottomrule", r"\end{tabular}", ""])
    econ_rows.extend([r"\bottomrule", r"\end{tabular}", ""])
    (PAPER_DATA_DIR / "v5_superloss_table.tex").write_text("\n".join(tex_rows), encoding="utf-8")
    (PAPER_DATA_DIR / "v5_economics_table.tex").write_text("\n".join(econ_rows), encoding="utf-8")
    (PAPER_DATA_DIR / "v5_superloss_macros.tex").write_text("\n".join(macro_lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strict", action="store_true", help="Fail if no engines exist or if real-human calibration check fails")
    args = ap.parse_args()

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    files = sorted(ENGINES_DIR.glob("*.json")) if ENGINES_DIR.exists() else []
    if not files:
        msg = f"[validate_benchmarks] No engine JSONs found in {ENGINES_DIR}"
        print(msg, file=sys.stderr if args.strict else sys.stdout)
        return 1 if args.strict else 0

    all_errors: list[str] = []
    entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for fp in files:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception as exc:
            all_errors.append(f"{fp.name}: JSON parse error: {exc}")
            continue
        errs = validate_entry(data, fp.name, schema)
        if errs:
            all_errors.extend(errs)
            continue
        eid = data["engine_id"]
        if eid in seen_ids:
            all_errors.append(f"{fp.name}: duplicate engine_id {eid}")
            continue
        seen_ids.add(eid)
        entries.append(data)

    if args.strict:
        humans = [e for e in entries if e["category"] == "real_human"]
        if not humans:
            all_errors.append("strict: at least one real_human calibration entry is required")
        else:
            for h in humans:
                ta = h["v5_super_loss"]["tier_a_common_band_4_8k"]
                if ta["max_env_prom_db_60_250hz"] > 3.5:
                    all_errors.append(
                        f"strict: real_human {h['engine_id']} has unexpected max_env_prom_db_60_250hz={ta['max_env_prom_db_60_250hz']:.2f} > 3.5 dB"
                    )

    if all_errors:
        print(f"[validate_benchmarks] FAIL ({len(all_errors)} errors):", file=sys.stderr)
        for e in all_errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    compile_outputs(entries)
    print(f"[validate_benchmarks] PASS: validated {len(entries)} entries & compiled summary JSON/CSV/MD + LaTeX tables.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
