#!/usr/bin/env python3
"""TEMPORARY parity-oracle harness for `xsr-metrics`.

This file exists only to produce the golden values that the Rust tests compare
against. It is deleted together with the Python scorer
(`scripts/eval_v6_competitor_superloss.py`, formula /v3, oracle commit 594ad86)
when the release rule "published numbers come from the Rust scorer" is met.

It imports the oracle (never modifies it) and calls its measurement functions
directly: no torch, no faster-whisper, no perceptual judges.

Environment (exact pins asserted by the oracle): numpy 1.26.x, scipy 1.16.3,
soxr 1.1.0.  See crates/xsr-metrics/README section in the task report for how
the pinned environment was built.

Usage (ORACLE_SRC = directory holding scripts/ and benchmarks/v6/ of 594ad86):

  oracle_dump.py synthetic  <fixtures_dir>
  oracle_dump.py clips      <golden_dir> <fixtures_dir>
  oracle_dump.py engine     <golden_dir> <engine_id> [workers]
  oracle_dump.py bootstrap  <golden_dir> <engine_id>
  oracle_dump.py resample   <golden_dir> <engine_id> <n_clips>
  oracle_dump.py bootidx    <fixtures_dir>
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ORACLE_SRC = Path(os.environ.get("ORACLE_SRC", "/mnt/xbabe3-external/xsr/v6_studio/claude/golden/oracle_src"))
sys.path.insert(0, str(ORACLE_SRC / "scripts"))
import numpy as np  # noqa: E402
import scipy.signal as sig  # noqa: E402
import soundfile as sf  # noqa: E402
import soxr  # noqa: E402
import eval_v6_competitor_superloss as O  # noqa: E402

BENCH_WAVS = Path("/mnt/xbabe3-external/xsr/v6_studio/bench_wavs")
BANK = Path("/mnt/xbabe3-external/xsr/v6_studio/refbank/human_ref_profiles_v6.json")
M64 = (1 << 64) - 1


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------
def fin(x):
    """float -> JSON (NaN/inf -> null)."""
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None


def summ(a):
    a = np.asarray(a, dtype=np.float64).ravel()
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "l1": float(np.sum(np.abs(a))),
        "l2sq": float(np.sum(a * a)),
        "head": [float(v) for v in a[:4]],
        "tail": [float(v) for v in a[-2:]],
    }


def jdump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, allow_nan=False)
        f.write("\n")


# ---------------------------------------------------------------------------
# Deterministic synthetic signals (integer arithmetic only; the Rust test
# crate implements the identical recurrence in `xsr_metrics::synth`)
# ---------------------------------------------------------------------------
def lcg_stream(n, seed):
    s = seed & M64
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        s = (s * 6364136223846793005 + 1442695040888963407) & M64
        out[i] = ((s >> 33) & 0x7FFFFFFF) - 0x40000000  # [-2^30, 2^30)
    return out


def synth_i16(kind, sr, secs, seed):
    """Return int16 samples. kind: 0 speech-like, 1 clockwork noise."""
    n = int(sr * secs)
    r = lcg_stream(n, seed)
    out = np.zeros(n, dtype=np.int64)
    if kind == 0:
        seg = sr // 2
        y1 = y2 = 0
        prev_noise = 0
        phase = 0
        for i in range(n):
            k = (i // seg) % 4
            j = i % seg
            noise = lambda amp: (int(r[i]) * amp) >> 30  # noqa: E731
            if k == 0:  # voiced, drifting pitch, abrupt onset, linear decay
                period = (sr // 160) + (j * (sr // 400)) // seg
                phase += 1
                x = 0
                if phase >= period:
                    phase = 0
                    x = 9000
                env = 1024 - (j * 768) // seg
                yv = x + ((y1 * 205) >> 7) - ((y2 * 102) >> 7)
                y2, y1 = y1, yv
                v = (yv * env) >> 10
                out[i] = v + noise(12)
            elif k == 2:  # fricative: differenced noise
                nz = noise(6000)
                out[i] = nz - prev_noise
                prev_noise = nz
                y1 = y2 = 0
            else:  # near-digital silence
                out[i] = noise(1)
                y1 = y2 = 0
    else:
        per = sr // 100  # 100 Hz clock
        for i in range(n):
            j = i % per
            tri = j if j < per // 2 else per - j
            gain = 256 + (tri * 768) // (per // 2)
            out[i] = ((int(r[i]) >> 15) * gain) >> 10
    return np.clip(out, -32768, 32767).astype(np.int16)


def write_synth_wav(path, kind, sr, secs, seed):
    x = synth_i16(kind, sr, secs, seed)
    sf.write(str(path), x, sr, subtype="PCM_16")
    return x


def sha_hex(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# per-clip result -> JSON
# ---------------------------------------------------------------------------
HOPKEYS = [str(hm) for hm, _ in O.CLOCK_HOPS_MS]
TILEKEYS = [str(hm) for hm, _ in O.TILE_HOPS_MS]


def result_to_json(r):
    ft = r["fric_tract"]
    ftj = {}
    for k, v in ft.items():
        if k == "pool_stds":
            ftj[k] = {str(kk): float(vv) for kk, vv in v.items()}
        elif isinstance(v, np.ndarray):
            ftj[k] = [float(x) for x in v]
        else:
            ftj[k] = float(v)
    return {
        "sr_orig": r["sr_orig"],
        "dur_s": r["dur_s"],
        "lead_silence_ms": r["lead_silence_ms"],
        "clk_48": {k: r["clk_48"][k] for k in HOPKEYS},
        "env_48_seg": summ(r["env_48_seg"]),
        "tiles_48": {k: {"rows": int(r["tiles_48"][k].shape[0]), **summ(r["tiles_48"][k])} for k in TILEKEYS},
        "fric_tract": ftj,
        "psht": fin(r["psht"]),
        "mid_sh": fin(r["mid_sh"]),
        "lpr_lk": summ(r["lpr_lk"]),
        "lpr_cr": summ(r["lpr_cr"]),
        "lpr_pvar": summ(r["lpr_pvar"]),
        "lpr_asym": summ(r["lpr_asym"]),
        "onset_r20": [float(v) for v in r["onset_r20"]],
        "onset_pre": [float(v) for v in r["onset_pre"]],
        "cycle_jitter_pct": fin(r["cycle_jitter_pct"]),
        "cycle_shimmer_db": fin(r["cycle_shimmer_db"]),
        "mod_gt_12_5hz": fin(r["mod_gt_12_5hz"]),
        "t_act": {"rows": int(r["t_act"].shape[0]), **summ(r["t_act"])},
        "t_prev": {"rows": int(r["t_prev"].shape[0]), **summ(r["t_prev"])},
        "t_next": {"rows": int(r["t_next"].shape[0]), **summ(r["t_next"])},
        "bp_vs": {"rows": int(r["bp_vs"].shape[0]), **summ(r["bp_vs"])},
        "bp_vf": {"rows": int(r["bp_vf"].shape[0]), **summ(r["bp_vf"])},
    }


# ---------------------------------------------------------------------------
# synthetic fixtures
# ---------------------------------------------------------------------------
def cmd_synthetic(fixtures_dir):
    import tempfile

    tmp = Path(os.environ.get("TMPDIR", "/mnt/xbabe3-external/xsr/v6_studio/claude/tmp")) / "synth_wavs"
    tmp.mkdir(parents=True, exist_ok=True)
    out = {"signals": {}, "kernels": {}}
    specs = [
        ("sp16", 0, 16000, 4.0, 12345),
        ("sp48", 0, 48000, 4.0, 777),
        ("ck48", 1, 48000, 4.0, 4242),
        ("ck16", 1, 16000, 4.0, 99),
    ]
    for name, kind, sr, secs, seed in specs:
        p = tmp / f"{name}.wav"
        x = write_synth_wav(p, kind, sr, secs, seed)
        r = O._analyze_clip_v6_worker(str(p))
        out["signals"][name] = {
            "kind": kind, "sr": sr, "secs": secs, "seed": seed,
            "i16_sha256": sha_hex(x),
            "worker": result_to_json(r) if r is not None else None,
        }
    # kernel-level fixtures on arbitrary arrays derived from the sp48/ck48 signals
    y48 = synth_i16(0, 48000, 4.0, 777).astype(np.float64) / 32768.0
    yb = O._bandpass_sos(y48, 4000.0, 7000.0, 48000)
    k = out["kernels"]
    k["bandpass_4_7k_48k"] = summ(yb)
    k["bandpass_1500_7000_16k"] = summ(O._bandpass_sos(synth_i16(0, 16000, 4.0, 12345).astype(np.float64) / 32768.0, 1500.0, 7000.0, 16000))
    k["clock_480"] = O._clock_texture_score(yb, hop=480)
    k["clock_557"] = O._clock_texture_score(yb, hop=557)
    segs = [O._env_seg_1ms(yb)]
    k["env_prom"] = O._envelope_prominence_from_segs(segs)
    # welch / quantile reproduction
    cat = np.concatenate(segs).astype(np.float64)
    nper = min(4096, len(cat))
    f, p = sig.welch(cat, fs=1000.0, nperseg=nper, noverlap=nper // 2, detrend="linear")
    k["welch"] = {"nper": nper, "psd": summ(p), "freqs_n": len(f)}
    e = np.random.default_rng(1).standard_normal(997)
    k["quantiles"] = {str(q): float(np.quantile(e, q)) for q in (0.05, 0.2, 0.25, 0.5, 0.7, 0.75, 0.9, 0.95)}
    k["quantiles_input_sha"] = sha_hex(e)
    # sosfiltfilt on pct-track-like input
    t = np.cumsum(synth_i16(1, 1000, 2.0, 5).astype(np.float64) / 3000.0).reshape(-1, 1) @ np.ones((1, 12))
    t = t + np.arange(12)[None, :]
    sos_s, sos_f = O._get_pct_bandpass_sos()
    k["pct_sos_slow"] = [[float(v) for v in row] for row in sos_s]
    k["pct_sos_fast"] = [[float(v) for v in row] for row in sos_f]
    act = np.ones(len(t), dtype=bool)
    act[100:130] = False
    vs, vf = O._extract_pct_bandpass_velocities(t, act)
    k["pct_vel"] = {"vs": summ(vs), "vf": summ(vf), "rows": int(vs.shape[0])}
    jdump(out, Path(fixtures_dir) / "synthetic_golden.json")
    print("wrote synthetic_golden.json")


# ---------------------------------------------------------------------------
# per-clip fixtures + large golden signals
# ---------------------------------------------------------------------------
CLIP_PICKS = [
    ("kitten_nano", 1), ("piper_amy_medium", 2), ("pocket_tts", 0),
    ("melotts", 3), ("xsr_v5_0_0_int8", 0), ("real_human_librittsr_24k", 1),
    ("real_human_jenny_l0_48k", 0),
]


def engine_files(eid):
    d = BENCH_WAVS / eid
    flacs = sorted(d.glob("*.flac"))
    if len(flacs) >= 5:
        return flacs
    return sorted(d.glob("*.wav"))


def stage_signals(path):
    """Exactly the preamble of O._analyze_clip_v6_worker."""
    y, sr = sf.read(str(path), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    rms_raw = float(np.sqrt(np.mean(y * y) + 1e-16))
    yn = y / rms_raw * 0.1
    y48 = soxr.resample(y, sr, O.SR, quality="HQ").astype(np.float64) if sr != O.SR else y
    y16 = soxr.resample(yn, sr, O.SR16, quality="HQ").astype(np.float64) if sr != O.SR16 else yn
    return y, sr, y48, y16


def cmd_clips(golden_dir, fixtures_dir):
    golden = Path(golden_dir)
    out = {}
    for eid, idx in CLIP_PICKS:
        files = O.select_canonical_clips(engine_files(eid), max_clips=100, wav_dir=BENCH_WAVS / eid)
        p = files[idx]
        y, sr, y48, y16 = stage_signals(p)
        r = O._analyze_clip_v6_worker(str(p))
        key = f"{eid}/{p.stem}"
        d = golden / "clips" / eid
        d.mkdir(parents=True, exist_ok=True)
        y.astype("<f8").tofile(d / f"{p.stem}.y.f64")
        y48.astype("<f8").tofile(d / f"{p.stem}.y48.f64")
        y16.astype("<f8").tofile(d / f"{p.stem}.y16.f64")
        out[key] = {
            "engine": eid, "uid": p.stem, "file": p.name, "sr": int(sr), "n": int(len(y)),
            "decoded_sha256": sha_hex(y),
            "y16_n": int(len(y16)), "y48_n": int(len(y48)),
            "y16_sha256": sha_hex(y16), "y48_sha256": sha_hex(y48),
            "worker": result_to_json(r) if r is not None else None,
        }
        print(key, sr, len(y), len(y16), len(y48))
    jdump(out, Path(fixtures_dir) / "clip_golden.json")


# ---------------------------------------------------------------------------
# engine-level
# ---------------------------------------------------------------------------
def excl_corpus(eid):
    return "librittsr" if eid == "real_human_librittsr_24k" else ("hifitts" if eid == "real_human_hifitts_44k" else None)


def cmd_engine(golden_dir, eid, workers=6):
    golden = Path(golden_dir)
    bank = json.loads(BANK.read_text())
    wavs = engine_files(eid)
    ev = O.evaluate_engine_audio_v6(
        eid, wavs, workers=int(workers), run_jpc=False, sentinel_joblib=None, clip_manifest_dir=None
    )
    clip_res = ev.pop("_clip_res")
    ex = excl_corpus(eid)
    dists = O.compute_human_distances_v3(ev["profile"], bank, exclude_corpus=ex)
    ta = dict(ev["tier_a"])
    for k in ("fric_erb_dist", "tract_slope_dist", "pct_joint_coupling_dist", "glottal_lpr_kurtosis_dist",
              "glottal_micro_dist", "pct_bandpass_dist"):
        ta[k] = dists[k]
    sel = [str(p) for p in ev["selected_paths"]]
    kept = {r["path"] for r in clip_res}
    dropped = [Path(p).stem for p in sel if p not in kept]
    rec = {
        "engine_id": eid,
        "exclude_corpus": ex,
        "selected_uids": [Path(p).stem for p in sel],
        "dropped_uids": dropped,
        "n_utts": ev["n_utts"],
        "total_audio_sec": ev["total_audio_sec"],
        "archive_sr_hz": ev["archive_sr_hz"],
        "lead_silence_ms_med": ev["lead_silence_ms_med"],
        "tier_a_common_band": ta,
        "tier_b": ev["tier_b"],
        "profile": ev["profile"],
        "dists": dists,
    }
    jdump(rec, golden / "engine" / f"{eid}.json")
    print(json.dumps(ta, indent=1))
    if os.environ.get("DUMP_PICKLE") == "1":
        with open(golden / "engine" / f"{eid}.clipres.pkl", "wb") as f:
            pickle.dump(clip_res, f)
    if eid in BOOT_ENGINES or os.environ.get("DUMP_BOOT") == "1":
        run_bootstrap(golden, eid, bank, clip_res)


# ---------------------------------------------------------------------------
# bootstrap: record the per-draw inputs handed to compute_v6_super_loss
# ---------------------------------------------------------------------------
BOOT_ENGINES = {"real_human_librittsr_24k", "kitten_nano"}


def cmd_bootstrap(golden_dir, eid):
    golden = Path(golden_dir)
    bank = json.loads(BANK.read_text())
    with open(golden / "engine" / f"{eid}.clipres.pkl", "rb") as f:
        clip_res = pickle.load(f)
    run_bootstrap(golden, eid, bank, clip_res)


def run_bootstrap(golden, eid, bank, clip_res):
    draws = []
    orig = O.compute_v6_super_loss

    def spy(m):
        draws.append(dict(m["tier_a_common_band"]))
        return orig(m)

    O.compute_v6_super_loss = spy
    comp, held = O.compute_bootstrap_ci_v6(
        clip_res, bank, exclude_corpus=excl_corpus(eid), fallback_utmos=3.5, fallback_wer=5.0
    )
    O.compute_v6_super_loss = orig
    jdump({"engine_id": eid, "n_clips": len(clip_res), "draws": [{k: fin(v) for k, v in d.items()} for d in draws],
           "comp_ci": comp, "held_ci": held}, golden / "engine" / f"{eid}.boot.json")
    print(eid, len(draws), comp, held)


def cmd_bootidx(fixtures_dir):
    out = {}
    for n in (100, 153):
        rng = np.random.default_rng(20260601)
        idx = rng.integers(0, n, size=(200, n))
        out[str(n)] = {
            "dtype": str(idx.dtype),
            "sha256_i64_le": hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest(),
            "first_row_head": [int(v) for v in idx[0, :10]],
            "last_row_tail": [int(v) for v in idx[-1, -10:]],
        }
    jdump(out, Path(fixtures_dir) / "bootstrap_indices.json")


# ---------------------------------------------------------------------------
# resampler goldens: first n clips of an engine, y16/y48 (as soxr produced)
# ---------------------------------------------------------------------------
def cmd_resample(golden_dir, eid, n=200):
    d = Path(golden_dir) / "resample" / eid
    d.mkdir(parents=True, exist_ok=True)
    files = O.select_canonical_clips(engine_files(eid), max_clips=100, wav_dir=BENCH_WAVS / eid)[: int(n)]
    for p in files:
        y, sr, y48, y16 = stage_signals(p)
        # soxr output is float32-valued; pass-through signals are recomputed in Rust
        if sr != O.SR16:
            assert np.all(y16.astype("<f4").astype("<f8") == y16)
            y16.astype("<f4").tofile(d / f"{p.stem}.y16.f32")
        if sr != O.SR:
            assert np.all(y48.astype("<f4").astype("<f8") == y48)
            y48.astype("<f4").tofile(d / f"{p.stem}.y48.f32")
    (d / "DONE").write_text("ok\n")


if __name__ == "__main__":
    cmd = sys.argv[1]
    args = sys.argv[2:]
    {
        "synthetic": cmd_synthetic, "clips": cmd_clips, "engine": cmd_engine,
        "bootstrap": cmd_bootstrap, "bootidx": cmd_bootidx, "resample": cmd_resample,
    }[cmd](*args)
