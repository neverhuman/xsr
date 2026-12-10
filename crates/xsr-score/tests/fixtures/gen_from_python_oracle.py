#!/usr/bin/env python3
"""Freeze the behaviour of benchmarks/v6/validate_benchmarks.py as test fixtures.

The Rust crate `xsr-score` replaces that Python file. Until the Python file is
deleted it is the oracle: this script runs it over generated inputs and stores
what it returned, and `tests/python_parity.rs` requires the Rust code to return
the same. Run it from the repository root:

    python3 crates/xsr-score/tests/fixtures/gen_from_python_oracle.py

It is deterministic (fixed seed, fixed timestamp), so re-running it on an
unchanged oracle must leave `git status` clean. It goes away in the same change
that removes the Python validator; the fixtures stay as the frozen record.
"""
from __future__ import annotations

import copy
import importlib.metadata
import json
import random
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "benchmarks" / "v6"))
import validate_benchmarks as vb  # noqa: E402
import jsonschema  # noqa: E402

STAMP = "2026-12-09T00:00:00Z"
SCHEMA = json.loads(vb.SCHEMA_PATH.read_text(encoding="utf-8"))
REAL = {
    p.name: json.loads(p.read_text(encoding="utf-8"))
    for p in sorted(vb.ENGINES_DIR.glob("*.json"))
    if not p.name.endswith(".clips.json")
}
PC_KEYS = ["utmos22_mean", "wer_pct"]
# The formula's waveform inputs, in the order the spec lists them.
TA_KEYS = [k for k in vb.FORMULA_SPEC["required_inputs"] if k not in PC_KEYS]
assert len(TA_KEYS) + len(PC_KEYS) == len(vb.FORMULA_SPEC["required_inputs"])
# Tier-A fields /v3 added. The committed receipts predate them, so a measured fixture row needs values.
V3_TA_DEFAULT = {
    "onset_rise20_ms_med": 2.84, "onset_pre_echo_db_med": 1.52, "lpc_phase_var_med": 0.41, "glottal_asym_med": 1.12,
    "cycle_jitter_pct_med": 0.83, "cycle_shimmer_db_med": 0.47, "glottal_micro_dist": 0.36, "pct_bandpass_dist": 0.142,
    "mod_gt_12_5hz_share": 0.0791,
}
V2 = ("xsr.hpl_v6_superloss/v2", vb.LEGACY_PENDING_FORMULA_HASHES["xsr.hpl_v6_superloss/v2"])


def dump(path: Path, head: dict, cases: list) -> None:
    """One case per line: compact enough to commit, still reviewable in a diff."""
    path.parent.mkdir(parents=True, exist_ok=True)
    one = lambda o: json.dumps(o, ensure_ascii=True, separators=(",", ":"))
    body = ",\n".join(one(c) for c in cases)
    path.write_text(one(head)[:-1] + ',"cases":[\n' + body + "\n]}\n", encoding="utf-8")


# --------------------------------------------------------------------------- composite cases
def composite_cases(rng: random.Random):
    """Random metric vectors around every hinge, with gaps, integers and exact-boundary values."""
    centres = {
        "max_tile_8pc_hop_sweep_pct": (36.98, 25.0), "max_env_prom_db_60_250hz": (2.123, 4.0),
        "max_clock_s_hop_sweep": (0.03207, 0.05), "glottal_micro_dist": (0.0, 0.8),
        "onset_rise20_ms_med": (2.5003, 2.5), "onset_pre_echo_db_med": (1.1357, 4.0), "pct_bandpass_dist": (0.0, 0.8),
        "psht_periodicity_2_4k": (0.34, 0.30), "midband_cepstral_sharpness": (3.5792, 2.0),
        "fric_erb_dist": (0.0, 0.6), "mod_gt_12_5hz_share": (0.114, 0.10),
        "utmos22_mean": (4.35, 1.5), "wer_pct": (3.5, 12.0),
    }
    boundary = {
        "max_tile_8pc_hop_sweep_pct": [36.98, 56.98, 0, 100], "max_env_prom_db_60_250hz": [2.123, 5.123],
        "max_clock_s_hop_sweep": [0.03207, 0.06007], "onset_rise20_ms_med": [2.5003, 3.4735, 0],
        "onset_pre_echo_db_med": [1.1357, 2.7426, -0.4712], "psht_periodicity_2_4k": [0.1927, 0.4917, 0.0143, 0.6701],
        "midband_cepstral_sharpness": [3.5792, 2.7139], "mod_gt_12_5hz_share": [0.0883, 0.1402, 0.0364, 0.1921, 0, 1],
        "utmos22_mean": [4.35, 3.55, 5], "wer_pct": [3.5, 8.5, 0, 4],
    }
    keys = TA_KEYS + PC_KEYS
    assert set(keys) == set(centres), sorted(set(keys) ^ set(centres))
    cases = []
    for i in range(400):
        vec = []
        for k in keys:
            centre, spread = centres[k]
            roll = rng.random()
            if roll < 0.04:
                v = None
            elif roll < 0.12 and k in boundary:
                v = rng.choice(boundary[k])
            elif roll < 0.16:
                v = round(centre + rng.uniform(-spread, spread))  # an integer
            elif roll < 0.60:
                v = round(centre + rng.uniform(-spread, spread), rng.choice([2, 3, 4, 5]))  # receipt-like precision
            else:
                v = centre + rng.uniform(-spread, spread)  # full double precision
            vec.append(v)
        if i % 9 == 0:  # make sure fully-populated rows dominate the ranked path
            vec = [0.0 if v is None else v for v in vec]
        n_ta = len(TA_KEYS)
        metrics = {"tier_a_common_band": dict(zip(TA_KEYS, vec[:n_ta])), "perceptual": dict(zip(PC_KEYS, vec[n_ta:]))}
        score, terms = vb.compute_v6_super_loss(metrics)
        heldout = vb.compute_v6_super_loss_heldout(metrics)
        cases.append([vec, score, heldout, None if terms is None else list(terms.values())])
    head = {
        "oracle": "benchmarks/v6/validate_benchmarks.py",
        "formula_version": vb.FORMULA_VERSION,
        "formula_version_sha256": vb.FORMULA_VERSION_SHA256,
        "python": sys.version.split()[0],
        "tier_a_keys": TA_KEYS,
        "perceptual_keys": PC_KEYS,
        "term_keys": list(vb.V6_WEIGHTS),
        "columns": ["inputs", "composite_score", "heldout_composite_score", "term_breakdown"],
    }
    return head, cases


# --------------------------------------------------------------------------- ranked roster
TB_FULL = {"air_12khz_ridge_db": 1.84, "tile_8pc_8_12k_pct": 31.2, "tile_8pc_12_16k_pct": 28.75}


def tb_template() -> dict:
    for e in REAL.values():
        tb = e["v6_super_loss"]["tier_b_studio_fullband"]
        if isinstance(tb, dict):
            return {k: TB_FULL.get(k, v) for k, v in tb.items()}
    keys = SCHEMA["properties"]["v6_super_loss"]["properties"]["tier_b_studio_fullband"]["required"]
    return {k: TB_FULL.get(k, 1.0) for k in keys}


def measured(base_name: str, engine_id: str, *, display=None, category=None, hw=None, host=None, rtfx="keep",
             native=None, archive=None, n_utts=100, ta=None, pc=None, tb="auto", sentinel=None, perf=None,
             anchors=("hifitts", "librittsr"), anchor_sha="8b430faf547e1d2fbc6861e56e799d2df1182a277fa52521c0ce317fa03cec0b",
             n_spk=40, ci=(0.9, 1.1), drop_economics=False) -> dict:
    e = copy.deepcopy(REAL[base_name])
    e["engine_id"] = engine_id
    if display is not None:
        e["display_name"] = display
    if category is not None:
        e["category"] = category
    af, p, sl = e["audio_format"], e["performance"], e["v6_super_loss"]
    if native is not None:
        af["native_sr_hz"] = native
    if archive is not None:
        af["archive_sr_hz"] = archive
    af["n_utts"] = n_utts
    if hw is not None:
        p["hardware_class"] = hw
    if host is not None:
        p["host_device"] = host
    if rtfx != "keep":
        p["rtfx_med"] = rtfx
    p.update(perf or {})
    sl["formula_version"], sl["formula_version_sha256"] = vb.FORMULA_VERSION, vb.FORMULA_VERSION_SHA256
    sl["tier_a_common_band"].update(V3_TA_DEFAULT)
    sl["tier_a_common_band"].update(ta or {})
    e["perceptual"].update({"wer_pct": 2.31, "wer_judge": vb.DEFAULT_WER_JUDGE, "wer_judge_version": "1.2.1",
                            "utmos_judge": vb.DEFAULT_UTMOS_JUDGE})
    e["perceptual"].update(pc or {})
    eff = min(af["native_sr_hz"], af["archive_sr_hz"])
    if tb == "auto":
        tb = None
        if eff >= 32000:
            tb = tb_template()
            if eff < 44100:
                tb["tile_8pc_12_16k_pct"] = None
    sl["tier_b_studio_fullband"] = tb
    e["anti_goodhart_sentinel"].update({"frozen_sentinel_p_human": None, "jpc_frozen_p_human_mean": None,
                                        "jpc_frozen_p_human_median": None})
    e["anti_goodhart_sentinel"].update(sentinel or {})
    prov = e["provenance"]
    prov.update({"scoring_mode": "waveform_measured", "git_sha": "1b7d49e", "anchor_corpus_ids": list(anchors),
                 "anchor_set_sha256": anchor_sha, "n_anchor_speakers": n_spk})
    m = {"tier_a_common_band": sl["tier_a_common_band"], "perceptual": e["perceptual"]}
    score, terms = vb.compute_v6_super_loss(m)
    held = vb.compute_v6_super_loss_heldout(m)
    assert score is not None, engine_id
    sl.update({"composite_score": score, "heldout_composite_score": held, "term_breakdown": terms,
               "composite_ci95": [round(score * ci[0], 4), round(score * ci[1] + 0.0004, 4)],
               "heldout_ci95": [round(held * ci[0], 4), round(held * ci[1] + 0.0007, 4)]})
    if drop_economics:
        e.pop("economics", None)
    return e


def ranked_roster() -> dict[str, dict]:
    human_ta = {"max_tile_8pc_hop_sweep_pct": 31.4, "max_env_prom_db_60_250hz": 1.62, "max_clock_s_hop_sweep": 0.0214,
                "pct_joint_coupling_dist": 0.03, "psht_periodicity_2_4k": 0.31, "midband_cepstral_sharpness": 4.12,
                "glottal_lpr_kurtosis_dist": 0.0, "fric_erb_dist": 0.02, "tract_slope_dist": 0.0,
                "onset_rise20_ms_med": 2.1, "onset_pre_echo_db_med": 0.4, "lpc_phase_var_med": 0.62, "glottal_asym_med": 0.9,
                "cycle_jitter_pct_med": 1.4, "cycle_shimmer_db_med": 0.71, "glottal_micro_dist": 0.03,
                "pct_bandpass_dist": 0.03, "mod_gt_12_5hz_share": 0.11}
    r: dict[str, dict] = {}

    def add(e: dict) -> None:
        r[f"{e['engine_id']}.json"] = e

    add(measured("real_human_jenny_l0_48k.json", "real_human_jenny_l0_48k", n_utts=153, ta=human_ta,
                 pc={"utmos22_mean": 4.41, "wer_pct": 1.9}, sentinel={"jpc_frozen_p_human_mean": 0.9712}))
    add(measured("real_human_librittsr_24k.json", "real_human_librittsr_24k", ta=dict(human_ta, pct_bandpass_dist=0.21, onset_pre_echo_db_med=-0.2),
                 pc={"utmos22_mean": 4.28, "wer_pct": 3.9}, anchors=("hifitts",), n_spk=3,
                 anchor_sha="985c3aca" + "0" * 52 + "4e88"))
    add(measured("real_human_hifitts_44k.json", "real_human_hifitts_44k", ta=dict(human_ta, max_env_prom_db_60_250hz=2.5),
                 pc={"utmos22_mean": 4.02, "wer_pct": 2.2}, anchors=("librittsr",), n_spk=37,
                 anchor_sha="3e63ce5ed65bf203e8aff4e6e8034684cc65fa4e9830277f8c17408c4303a95e"))
    add(measured("xsr_v5_0_0_int8.json", "xsr_v6_0_0_int8", display="XSR v6.0.0 (INT8, 1 core)", host="Apple M3 Ultra", rtfx=74.8,
                 ta={"max_tile_8pc_hop_sweep_pct": 38.2, "max_env_prom_db_60_250hz": 2.31, "pct_joint_coupling_dist": 0.142},
                 pc={"utmos22_mean": 4.31, "wer_pct": 2.05}, sentinel={"frozen_sentinel_p_human": 0.4417,
                                                                      "jpc_frozen_p_human_mean": 0.6123,
                                                                      "jpc_frozen_p_human_median": 0.64},
                 perf={"compute_ttfa_ms": 9.8, "lead_silence_ms_med": 51.2, "audible_ttfa_ms": 61.0, "true_ttfa_ms_med": 61.0}))
    add(measured("xsr_v5_0_0_int8.json", "xsr_v6_0_0_tracka_int8", display="XSR v6.0.0 Track A (INT8, 1 core)",
                 host="AMD EPYC 7B12 (Zen 2)", rtfx=18.8,
                 ta={"max_tile_8pc_hop_sweep_pct": 38.2, "max_env_prom_db_60_250hz": 2.31, "pct_bandpass_dist": 0.0,
                     "glottal_micro_dist": 0.0, "onset_rise20_ms_med": 3.0, "mod_gt_12_5hz_share": 0.21},
                 pc={"utmos22_mean": 4.31, "wer_pct": 2.05}, sentinel={"frozen_sentinel_p_human": 0.5},
                 perf={"compute_ttfa_ms": None, "audible_ttfa_ms": 71.5}, drop_economics=True))
    add(measured("kokoro_82m.json", "kokoro_82m", pc={"wer_pct": 1.52},
                 ta={"onset_rise20_ms_med": 1.9, "onset_pre_echo_db_med": -1.25, "psht_periodicity_2_4k": 0.55,
                     "midband_cepstral_sharpness": 2.9, "mod_gt_12_5hz_share": 0.05}))
    add(measured("kokoro_82m.json", "special_chars", display='R&D_100% #1, "quoted" \\ café \U0001f600',
                 host="Intel Xeon, 2 sockets", rtfx=0.62, native=22050, archive=22050,
                 ta={"max_tile_8pc_hop_sweep_pct": 71.25, "max_env_prom_db_60_250hz": 6.4, "max_clock_s_hop_sweep": 0.09},
                 pc={"utmos22_mean": 3.105, "wer_pct": 11.875}, perf={"compute_ttfa_ms": None, "audible_ttfa_ms": None}))
    add(measured("kokoro_82m.json", "slow_cuda_4090", category="oss_gpu", hw="gpu_cuda", host="NVIDIA RTX 4090", rtfx=0.05,
                 pc={"wer_pct": 44.0}))
    add(measured("kokoro_82m.json", "cuda_a10g_32k", category="oss_gpu", hw="gpu_cuda", host="NVIDIA A10G", rtfx=12.3,
                 native=32000, archive=32000, pc={"wer_pct": 5.0}))
    add(measured("kokoro_82m.json", "metal_44k_16k", category="oss_gpu", hw="gpu_metal", host="Apple M4 Max (Metal)",
                 rtfx=3.25, native=44100, archive=16000, pc={"wer_pct": 5.0}))
    add(measured("kokoro_82m.json", "no_speed", rtfx=None, native=48000, archive=48000, pc={"wer_pct": 6.25},
                 sentinel={"jpc_frozen_p_human_mean": 0.25}))
    add(measured("kokoro_82m.json", "apple_generic", host="Apple Silicon (unspecified)", rtfx=250.0, native=44100,
                 archive=44100, pc={"wer_pct": 3.0, "utmos22_mean": 4.6}))
    pending = copy.deepcopy(r["kokoro_82m.json"])
    pending["engine_id"] = "still_pending"
    pending["display_name"] = "Still Pending (fixture)"
    pending["provenance"]["scoring_mode"] = "v5_migrated_pending_wav_rescore"
    pending["v6_super_loss"]["composite_score"] = None
    pending["v6_super_loss"]["heldout_composite_score"] = None
    pending["v6_super_loss"]["term_breakdown"] = None
    pending["v6_super_loss"]["composite_ci95"] = None
    pending["v6_super_loss"]["heldout_ci95"] = None
    add(pending)
    return r


def python_compile(entries_by_file: dict[str, dict], *, strict=True, require_ranked_humans=True):
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "engines").mkdir()
        for name, e in entries_by_file.items():
            (root / "engines" / name).write_text(json.dumps(e, indent=2) + "\n", encoding="utf-8")
        entries, errors = vb.validate_directory(root / "engines", vb.SCHEMA_PATH, strict=strict,
                                                require_ranked_humans=require_ranked_humans)
        assert not errors, errors
        master = vb.compile_outputs(entries, summary_dir=root / "summary", paper_data_dir=root / "paper")
        files = {p.name: p.read_bytes() for d in ("summary", "paper") for p in sorted((root / d).iterdir())}
    j = files["leaderboard_v6_superloss.json"].decode("utf-8")
    assert j.count(master["compiled_utc"]) == 1
    files["leaderboard_v6_superloss.json"] = j.replace(master["compiled_utc"], STAMP).encode("utf-8")
    return files


# --------------------------------------------------------------------------- mutations
def apply_ops(data, ops):
    data = copy.deepcopy(data)
    for op in ops:
        path = op["path"]
        node = data
        for key in path[:-1]:
            node = node[key]
        if op["op"] == "del":
            del node[path[-1]]
        else:
            node[path[-1]] = copy.deepcopy(op["value"])
    return data


def oracle_entry(data, filename):
    finite: list[str] = []
    vb._check_finite(data, filename, finite)
    schema_locs = sorted({".".join(str(p) for p in e.path) or "<root>"
                          for e in jsonschema.Draft202012Validator(SCHEMA).iter_errors(data)})
    n_schema = sum(1 for _ in jsonschema.Draft202012Validator(SCHEMA).iter_errors(data))
    try:
        errs = vb.validate_entry(data, filename, SCHEMA)
    except Exception as exc:  # the oracle is not total: badly typed sections raise
        return {"finite": finite, "schema_paths": schema_locs, "crash": type(exc).__name__}
    assert errs[: len(finite)] == finite
    return {"finite": finite, "schema_paths": schema_locs, "rules": errs[len(finite) + n_schema:]}


def mutation_cases(ranked: dict[str, dict]) -> list[dict]:
    bases = {f"ranked/{k}": v for k, v in ranked.items()}
    bases.update({f"real/{k}": REAL[k] for k in ("kokoro_82m.json", "real_human_jenny_l0_48k.json", "xsr_v5_0_0_int8.json")})
    cases: list[dict] = []

    def case(name, base, ops, filename=None):
        fname = filename or base.split("/", 1)[1]
        cases.append({"name": name, "base": base, "ops": ops, "filename": fname,
                      "python": oracle_entry(apply_ops(bases[base], ops), fname)})

    def setv(path, value):
        return {"op": "set", "path": path, "value": value}

    def delv(path):
        return {"op": "del", "path": path}

    X = "ranked/xsr_v6_0_0_int8.json"
    K = "ranked/kokoro_82m.json"
    P = "ranked/still_pending.json"
    for b in bases:
        case(f"unchanged::{b}", b, [])
    case("filename mismatch", X, [], filename="other.json")
    case("engine_id renamed", X, [setv(["engine_id"], "renamed")])

    # Generic structure damage on a ranked and a pending receipt.
    junk = [None, "x", 1.5, 7, True, [], {}]
    for b in (X, P):
        e = bases[b]
        for top in e:
            case(f"del {top} [{b}]", b, [delv([top])])
            for j, v in enumerate(junk):
                case(f"{top}=junk{j} [{b}]", b, [setv([top], v)])
            if isinstance(e[top], dict):
                for sub in e[top]:
                    case(f"del {top}.{sub} [{b}]", b, [delv([top, sub])])
                    for j, v in enumerate([None, "x", -1.5, True]):
                        case(f"{top}.{sub}=junk{j} [{b}]", b, [setv([top, sub], v)])
                    if isinstance(e[top][sub], dict) and b == X:
                        for leaf in e[top][sub]:
                            case(f"del {top}.{sub}.{leaf} [{b}]", b, [delv([top, sub, leaf])])
                            for j, v in enumerate([None, "x", -1.0]):
                                case(f"{top}.{sub}.{leaf}=v{j} [{b}]", b, [setv([top, sub, leaf], v)])
        case(f"extra top key [{b}]", b, [setv(["surprise"], 1)])
        case(f"extra nested key [{b}]", b, [setv(["performance", "surprise"], 1)])

    SL, TA, TB, PV, PF, AF, PC, AG = (["v6_super_loss"], ["v6_super_loss", "tier_a_common_band"],
                                      ["v6_super_loss", "tier_b_studio_fullband"], ["provenance"], ["performance"],
                                      ["audio_format"], ["perceptual"], ["anti_goodhart_sentinel"])
    # RT-31 first-audio arithmetic.
    for c, ls, a in [(10.0, 50.0, 60.4), (10.0, 50.0, 60.6), (10, 50, 61), (None, 50.0, 99.0), (10.0, 50.0, 59.4), (1, 2, 3.5),
                     (10.0, 50.0, 60.55), (10.0, 50.0, 59.45), (10.0, 50.0, 60.5), (0, 0, 0.5), (0, 0, 0.51)]:
        case(f"rt31 {c}+{ls} vs {a}", X, [setv(PF + ["compute_ttfa_ms"], c), setv(PF + ["lead_silence_ms_med"], ls),
                                          setv(PF + ["audible_ttfa_ms"], a)])
    # RT-8 /tmp paths.
    for key in ("source_receipt_path", "clip_manifest_path"):
        for v in ("/tmp/x", "/tmp", "/tmpx/y", "/var/tmp/x", None):
            case(f"rt8 {key}={v}", X, [setv(PV + [key], v)])
    # RT-9 sample-rate gating.
    tb = tb_template()
    for native, archive in [(16000, 16000), (22050, 16000), (24000, 24000), (32000, 32000), (44100, 32000), (44100, 44100),
                            (48000, 48000), (48000, 16000), (48000.0, 48000), (31999, 96000), (44099, 44100)]:
        for label, tbv in [("null", None), ("full", tb), ("no12_16", dict(tb, tile_8pc_12_16k_pct=None)),
                           ("noair", dict(tb, air_12khz_ridge_db=None))]:
            for jpc in (None, 0.5):
                case(f"rt9 {native}/{archive} tb={label} jpc={jpc}", X,
                     [setv(AF + ["native_sr_hz"], native), setv(AF + ["archive_sr_hz"], archive), setv(TB, tbv),
                      setv(AG + ["jpc_frozen_p_human_mean"], jpc)])
    case("rt9 jpc median only", K, [setv(AG + ["jpc_frozen_p_human_median"], 0.4)])
    case("rt9 archive missing", X, [delv(AF + ["archive_sr_hz"])])
    # Sentinel flag.
    for v in (False, None, 1, "true"):
        case(f"sentinel excluded={v!r}", X, [setv(AG + ["excluded_from_training_target"], v)])
    # Tile range.
    for key in ("tile_8pc_10ms_pct", "max_tile_8pc_hop_sweep_pct"):
        for v in (-0.01, 0, 100, 100.0, 100.01, 250):
            case(f"range {key}={v}", P, [setv(TA + [key], v)])
    # RT-26 formula pin.
    case("rt26 version", X, [setv(SL + ["formula_version"], "xsr.hpl_v6_superloss/v1")])
    case("rt26 sha", X, [setv(SL + ["formula_version_sha256"], "0" * 64)])
    case("rt26 sha upper", X, [setv(SL + ["formula_version_sha256"], vb.FORMULA_VERSION_SHA256.upper())])
    # A ranked row must carry the current formula; the legacy pair is for pending rows only.
    case("rt26 measured with legacy pair", X, [setv(SL + ["formula_version"], V2[0]), setv(SL + ["formula_version_sha256"], V2[1])])
    case("rt26 measured legacy version, current sha", X, [setv(SL + ["formula_version"], V2[0])])
    case("rt26 measured current version, legacy sha", X, [setv(SL + ["formula_version_sha256"], V2[1])])
    cur = (vb.FORMULA_VERSION, vb.FORMULA_VERSION_SHA256)
    for label, fv, fsha in [("current pair", *cur), ("legacy pair", *V2), ("legacy version, current sha", V2[0], cur[1]),
                            ("current version, legacy sha", cur[0], V2[1]), ("legacy version, zero sha", V2[0], "0" * 64),
                            ("unknown version, zero sha", "xsr.hpl_v6_superloss/v1", "0" * 64),
                            ("unknown version, null sha", "xsr.hpl_v6_superloss/v9", None),
                            ("null version, null sha", None, None), ("null version, legacy sha", None, V2[1]),
                            ("number version", 3, cur[1]), ("list version", [V2[0]], V2[1]),
                            ("legacy version, null sha", V2[0], None), ("legacy pair upper", V2[0], V2[1].upper())]:
        case(f"rt26 pending {label}", P, [setv(SL + ["formula_version"], fv), setv(SL + ["formula_version_sha256"], fsha)])
    # RT-22 clip counts and intervals.
    for n in (99, 101, 153, 100.0, 1):
        case(f"rt22 n_utts={n}", X, [setv(AF + ["n_utts"], n)])
    for n in (100, 153, 153.0, 152):
        case(f"rt22 jenny n_utts={n}", "ranked/real_human_jenny_l0_48k.json", [setv(AF + ["n_utts"], n)])
    for ci in ([0.2, 0.1], [0.1], [0.1, 0.2, 0.3], None, [0, 0], [0.1, 0.1], ["a", 1], [-0.1, 0.2], [0.1, None], [1, 2]):
        for key in ("composite_ci95", "heldout_ci95"):
            case(f"rt22 {key}={ci}", X, [setv(SL + [key], ci)])
    for key in ("composite_ci95", "heldout_ci95"):
        case(f"rt22 pending {key} set", P, [setv(SL + [key], [0.1, 0.2])])
    # Composite, held-out and breakdown agreement.
    sc = bases[X]["v6_super_loss"]["composite_score"]
    hs = bases[X]["v6_super_loss"]["heldout_composite_score"]
    for d in (0.0009, 0.00101, -0.0009, -0.0011, 0.5):
        case(f"composite off by {d}", X, [setv(SL + ["composite_score"], round(sc + d, 6))])
        case(f"heldout off by {d}", X, [setv(SL + ["heldout_composite_score"], round(hs + d, 6))])
        case(f"term off by {d}", X, [setv(SL + ["term_breakdown", "term_wer"], round(d, 6))])
    case("composite null", X, [setv(SL + ["composite_score"], None)])
    case("heldout null", X, [setv(SL + ["heldout_composite_score"], None)])
    case("breakdown null", X, [setv(SL + ["term_breakdown"], None)])
    for k in TA_KEYS:
        case(f"measured input {k}=null", X, [setv(TA + [k], None)])
        case(f"measured input {k} moved", X, [setv(TA + [k], bases[X]["v6_super_loss"]["tier_a_common_band"][k] + 0.75)])
    for k in PC_KEYS:
        case(f"measured input {k}=null", X, [setv(PC + [k], None)])
        case(f"measured input {k} moved", X, [setv(PC + [k], bases[X]["perceptual"][k] + 0.75)])
    case("measured input nan", X, [setv(TA + ["fric_erb_dist"], float("nan"))])
    case("measured input inf", X, [setv(PC + ["wer_pct"], float("inf"))])
    case("nested -inf in array", X, [setv(SL + ["composite_ci95"], [float("-inf"), 1.0])])
    # RT-3 judges.
    for key in ("wer_judge", "utmos_judge"):
        for v in (None, "openai/whisper-large-v3", ""):
            case(f"rt3 {key}={v!r}", X, [setv(PC + [key], v)])
    # RT-10, RT-5, RT-11 provenance.
    good = "ab" * 32
    for key in ("uid_list_sha256", "anchor_set_sha256"):
        for v in (None, good[:-1], good + "0", good.upper(), "g" * 64, ""):
            case(f"{key}={v!r}", X, [setv(PV + [key], v)])
    for anchors in ([], None, ["Jenny"], ["hifitts", "x_jenny_y"], ["librittsr"], ["xsr_v6_0_0_int8"], "hifitts"):
        case(f"anchors={anchors!r}", X, [setv(PV + ["anchor_corpus_ids"], anchors)])
    for anchors in (["LibriTTS-R"], ["hifitts", "libri"], ["real_human_librittsr_24k"], ["hifitts"]):
        case(f"librittsr row anchors={anchors!r}", "ranked/real_human_librittsr_24k.json",
             [setv(PV + ["anchor_corpus_ids"], anchors)])
    for anchors in (["HiFi"], ["real_human_hifitts_44k"], ["librittsr"]):
        case(f"hifitts row anchors={anchors!r}", "ranked/real_human_hifitts_44k.json",
             [setv(PV + ["anchor_corpus_ids"], anchors)])
    for n in (2, 3, 0, None, 3.0, "3"):
        case(f"n_anchor_speakers={n!r}", X, [setv(PV + ["n_anchor_speakers"], n)])
    # A pending row must stay unranked.
    case("pending with composite", P, [setv(SL + ["composite_score"], 0.3)])
    case("pending with heldout", P, [setv(SL + ["heldout_composite_score"], 0.3)])
    case("pending with breakdown", P,
         [setv(SL + ["term_breakdown"], bases[X]["v6_super_loss"]["term_breakdown"])])
    case("scoring_mode flipped to measured", P, [setv(PV + ["scoring_mode"], "waveform_measured")])
    case("scoring_mode flipped to pending", X, [setv(PV + ["scoring_mode"], "v5_migrated_pending_wav_rescore")])
    case("scoring_mode unknown", X, [setv(PV + ["scoring_mode"], "guessed")])
    return cases


# --------------------------------------------------------------------------- directory cases
def rescore_ops(entry: dict, ops: list[dict]) -> list[dict]:
    """`ops`, plus the ops that make the recorded composite agree with the edited metrics."""
    e = apply_ops(entry, ops)
    m = {"tier_a_common_band": e["v6_super_loss"]["tier_a_common_band"], "perceptual": e["perceptual"]}
    score, terms = vb.compute_v6_super_loss(m)
    held = vb.compute_v6_super_loss_heldout(m)
    sl = ["v6_super_loss"]
    return ops + [
        {"op": "set", "path": sl + ["composite_score"], "value": score},
        {"op": "set", "path": sl + ["heldout_composite_score"], "value": held},
        {"op": "set", "path": sl + ["term_breakdown"], "value": terms},
        {"op": "set", "path": sl + ["composite_ci95"], "value": [0.0, round(score + 0.01, 4)]},
        {"op": "set", "path": sl + ["heldout_ci95"], "value": [0.0, round(held + 0.01, 4)]},
    ]


def directory_cases(ranked: dict[str, dict]) -> list[dict]:
    """Roster-level rules. A file is {"base": <fixture>, "ops": [...]} or {"text": <raw>}."""
    bases = {f"ranked/{k}": v for k, v in ranked.items()}
    bases.update({f"real/{k}": REAL[k] for k in REAL})
    out = []
    R = {k: {"base": f"ranked/{k}", "ops": []} for k in ranked}

    def real(name, ops=()):
        return {"base": f"real/{name}", "ops": list(ops)}

    def run(name, files: dict[str, dict], *, strict, require_ranked_humans=False, roster=None):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eng = root / "benchmarks" / "v6" / "engines"
            eng.mkdir(parents=True)
            for fname, spec in files.items():
                text = spec["text"] if "text" in spec else json.dumps(apply_ops(bases[spec["base"]], spec["ops"]), indent=2)
                (eng / fname).write_text(text, encoding="utf-8")
            saved = (vb.ENGINES_DIR, vb.REPO_ROOT)
            if roster is not None:
                v5 = root / "benchmarks" / "v5" / "engines"
                v5.mkdir(parents=True)
                for rid in roster:
                    (v5 / f"{rid}.json").write_text("{}", encoding="utf-8")
                vb.ENGINES_DIR, vb.REPO_ROOT = eng, root
            try:
                try:
                    entries, errors = vb.validate_directory(eng, vb.SCHEMA_PATH, strict=strict,
                                                            require_ranked_humans=require_ranked_humans)
                    py = {"valid_ids": [e["engine_id"] for e in entries],
                          # parse-error text is implementation specific; keep the stable prefix only
                          "errors": [e.split("JSON parse error:")[0] + "JSON parse error:" if "JSON parse error:" in e
                                     else e.replace(str(eng), "<ENGINES_DIR>") for e in errors]}
                except Exception as exc:
                    py = {"crash": type(exc).__name__}
            finally:
                vb.ENGINES_DIR, vb.REPO_ROOT = saved
        out.append({"name": name, "files": files, "strict": strict, "require_ranked_humans": require_ranked_humans,
                    "roster": roster, "python": py})

    humans = [k for k in ranked if k.startswith("real_human")]
    H = "real_human_hifitts_44k.json"
    TA, PC = ["v6_super_loss", "tier_a_common_band"], ["perceptual"]
    run("ranked roster, strict", R, strict=True, require_ranked_humans=True)
    run("ranked roster, lenient", R, strict=False)
    run("empty, strict", {}, strict=True)
    run("empty, lenient", {}, strict=False)
    run("one human only", {k: v for k, v in R.items() if k not in humans[:2]}, strict=True)
    run("no humans", {k: v for k, v in R.items() if k not in humans}, strict=True)
    run("unparsable file", dict(R, **{"broken.json": {"text": "{not json"}}), strict=True)
    unrank = [
        {"op": "set", "path": ["provenance", "scoring_mode"], "value": "v5_migrated_pending_wav_rescore"},
        {"op": "set", "path": ["v6_super_loss", "composite_score"], "value": None},
        {"op": "set", "path": ["v6_super_loss", "heldout_composite_score"], "value": None},
        {"op": "set", "path": ["v6_super_loss", "term_breakdown"], "value": None},
        {"op": "set", "path": ["v6_super_loss", "composite_ci95"], "value": None},
        {"op": "set", "path": ["v6_super_loss", "heldout_ci95"], "value": None},
    ]
    run("human still pending while systems are ranked", dict(R, **{H: {"base": f"ranked/{H}", "ops": unrank}}), strict=True)
    one_ranked_human = dict(R)
    one_ranked_human[H] = {"base": f"ranked/{H}", "ops": unrank}
    one_ranked_human["real_human_librittsr_24k.json"] = {"base": "ranked/real_human_librittsr_24k.json", "ops": unrank}
    run("only one ranked human while systems are ranked", one_ranked_human, strict=True)
    only_pending = {k: {"base": f"ranked/{k}", "ops": unrank} for k in ("kokoro_82m.json", H, "real_human_librittsr_24k.json", "real_human_jenny_l0_48k.json")}
    run("all pending, strict", only_pending, strict=True)
    run("all pending, require ranked humans", only_pending, strict=True, require_ranked_humans=True)
    hot = rescore_ops(ranked[H], [{"op": "set", "path": TA + ["max_env_prom_db_60_250hz"], "value": 3.51}])
    run("human above the envelope ceiling", dict(R, **{H: {"base": f"ranked/{H}", "ops": hot}}), strict=True)
    worse = rescore_ops(ranked[H], [{"op": "set", "path": PC + ["utmos22_mean"], "value": 3.0},
                                    {"op": "set", "path": PC + ["wer_pct"], "value": 9.0}])
    run("human above the composite ceiling", dict(R, **{H: {"base": f"ranked/{H}", "ops": worse}}), strict=True)
    edge = rescore_ops(ranked[H], [{"op": "set", "path": TA + ["max_env_prom_db_60_250hz"], "value": 3.5}])
    run("human exactly at the envelope ceiling", dict(R, **{H: {"base": f"ranked/{H}", "ops": edge}}), strict=True)
    nophys = unrank + [{"op": "set", "path": TA + ["pct_joint_coupling_dist"], "value": None}]
    run("pending human without physics", dict(only_pending, **{H: {"base": f"ranked/{H}", "ops": nophys}}), strict=True)
    noanchor = unrank + [{"op": "set", "path": ["provenance", "anchor_set_sha256"], "value": None}]
    run("pending human without an anchor hash", dict(only_pending, **{H: {"base": f"ranked/{H}", "ops": noanchor}}), strict=True)
    zeroed = [{"op": "set", "path": ["v6_super_loss", "composite_score"], "value": 0.0}]
    run("invalid receipt is excluded and reported", dict(R, **{"kokoro_82m.json": {"base": "ranked/kokoro_82m.json", "ops": zeroed}}),
        strict=True, require_ranked_humans=True)
    ids = [k[:-5] for k in ranked]
    run("roster complete", R, strict=True, roster=ids[:5])
    run("roster drops two systems", R, strict=True, roster=ids[:3] + ["zz_dropped", "aa_dropped"])
    run("roster ignored when lenient", R, strict=False, roster=["zz_dropped"])
    run("the 31 committed receipts, strict", {k: real(k) for k in REAL}, strict=True)
    return out


def main() -> None:
    rng = random.Random(20261209)
    head, cases = composite_cases(rng)
    dump(OUT / "composite_cases.json", head, cases)

    ranked = ranked_roster()
    for stale in (OUT / "ranked" / "engines").glob("*.json"):
        stale.unlink()
    for name, e in ranked.items():
        p = OUT / "ranked" / "engines" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(e, indent=2) + "\n", encoding="utf-8")
    for name, data in python_compile(ranked).items():
        p = OUT / "ranked" / "expected" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    (OUT / "ranked" / "expected" / "COMPILED_UTC").write_text(STAMP + "\n", encoding="utf-8")

    muts = mutation_cases(ranked)
    dump(OUT / "mutations.json", {"oracle": "benchmarks/v6/validate_benchmarks.py::validate_entry",
                                  "jsonschema": importlib.metadata.version("jsonschema")}, muts)
    dirs = directory_cases(ranked)
    dump(OUT / "directory_cases.json", {"oracle": "benchmarks/v6/validate_benchmarks.py::validate_directory"}, dirs)
    crashed = sum(1 for c in muts if "crash" in c["python"])
    print(f"composite cases {len(cases)} | ranked receipts {len(ranked)} | mutations {len(muts)} "
          f"({crashed} crash the oracle) | directory cases {len(dirs)}")


if __name__ == "__main__":
    main()
