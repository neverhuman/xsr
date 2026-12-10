"""Unit & smoke tests for `xsr.export` SWA/config fixes, `eval_v6_gate.py`, and `certify_v6_release.py`."""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file

from xsr.export import (
    SCHEMA_V5,
    SCHEMA_V6,
    acoustic_config_from_dict,
    export_bundle,
    extract_state_dict,
    load_models_from_checkpoints,
    vocos_config_from_dict,
)
from xsr.hvo6.splits import compute_manifest_sha256
from xsr.models.acoustic import ACOUSTIC_PRESETS, XsrAcousticModel
from xsr.models.vocos import VOCOS_PRESETS, VocosConfig, XsrVocos

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def _load_script(rel_path: str, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, str(REPO_ROOT / rel_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _scaled_state_dict(model: torch.nn.Module, fill_value: float) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            out[k] = torch.full_like(v, fill_value)
        else:
            out[k] = v.clone()
    return out


def _save_ckpt_fast(obj: dict[str, Any], path: Path) -> None:
    """Serialize checkpoint in-memory first to avoid hundreds of tiny zipfile writes on exFAT/USB storage."""
    buf = io.BytesIO()
    torch.save(obj, buf)
    path.write_bytes(buf.getvalue())


# ---------------------------------------------------------------------------
# 1. `python/xsr/xsr/export.py` SWA + VocosConfig.from_dict Bug Fixes
# ---------------------------------------------------------------------------


def test_export_prefers_swa_and_vocoder_swa_over_ema_e2e(tmp_path: Path):
    """Pure Convex SWA checkpoints (`swa`, `acoustic_swa`, `vocoder_swa`) MUST be exported over stale EMA/raw."""
    ac_cfg = ACOUSTIC_PRESETS["XSR_TINY"]
    voc_cfg = VOCOS_PRESETS["VOCOS_TINY"]
    ac_base = XsrAcousticModel(ac_cfg).eval()
    voc_base = XsrVocos(voc_cfg).eval()

    # Case A: Stage 2/3 E2E checkpoint (`cfg` + `vocoder_cfg`, `swa` + `vocoder_swa`)
    ckpt_e2e = tmp_path / "e2e_stage3_v6_swa.pt"
    _save_ckpt_fast(
        {
            "schema": "xsr.ckpt.e2e/v6",
            "cfg": {**ac_cfg.to_dict(), "extra_train_meta": "ignored"},
            "vocoder_cfg": {**voc_cfg.to_dict(), "preset": "VOCOS_TINY", "git_sha": "1b7d49e"},
            "acoustic": _scaled_state_dict(ac_base, 1.0),
            "ema": _scaled_state_dict(ac_base, 2.0),
            "swa": _scaled_state_dict(ac_base, 3.5),
            "vocoder": _scaled_state_dict(voc_base, 10.0),
            "vocoder_ema": _scaled_state_dict(voc_base, 20.0),
            "vocoder_swa": _scaled_state_dict(voc_base, 35.0),
        },
        ckpt_e2e,
    )
    ac_loaded, voc_loaded, keys = load_models_from_checkpoints(e2e_ckpt=str(ckpt_e2e))
    assert keys == {"acoustic_key": "swa", "vocoder_key": "vocoder_swa"}
    ac_first_fp = next(p for p in ac_loaded.parameters() if p.is_floating_point())
    voc_first_fp = next(p for p in voc_loaded.parameters() if p.is_floating_point())
    assert torch.allclose(ac_first_fp, torch.full_like(ac_first_fp, 3.5))
    assert torch.allclose(voc_first_fp, torch.full_like(voc_first_fp, 35.0))

    # Case B: explicit `acoustic_swa` takes precedence over `swa`
    ckpt_ac_swa = tmp_path / "e2e_ac_swa.pt"
    _save_ckpt_fast(
        {
            "acoustic_cfg": ac_cfg.to_dict(),
            "vocos_cfg": {**voc_cfg.to_dict(), "schema_note": "extra"},
            "acoustic_swa": _scaled_state_dict(ac_base, 4.25),
            "swa": _scaled_state_dict(ac_base, 3.5),
            "ema": _scaled_state_dict(ac_base, 2.0),
            "vocoder_swa": _scaled_state_dict(voc_base, 42.5),
            "vocoder_ema": _scaled_state_dict(voc_base, 20.0),
        },
        ckpt_ac_swa,
    )
    ac_b, voc_b, keys_b = load_models_from_checkpoints(e2e_ckpt=str(ckpt_ac_swa))
    assert keys_b == {"acoustic_key": "acoustic_swa", "vocoder_key": "vocoder_swa"}
    assert torch.allclose(next(p for p in ac_b.parameters()), torch.full_like(ac_first_fp, 4.25))
    assert torch.allclose(next(p for p in voc_b.parameters()), torch.full_like(voc_first_fp, 42.5))

    # Case C: pre-SWA checkpoint (`swa: None`, `vocoder_swa: None`) cleanly falls back to EMA
    ckpt_pre_swa = tmp_path / "e2e_pre_swa.pt"
    _save_ckpt_fast(
        {
            "cfg": ac_cfg.to_dict(),
            "vocoder_cfg": voc_cfg.to_dict(),
            "acoustic": _scaled_state_dict(ac_base, 1.0),
            "ema": _scaled_state_dict(ac_base, 2.0),
            "swa": None,
            "vocoder": _scaled_state_dict(voc_base, 10.0),
            "vocoder_ema": _scaled_state_dict(voc_base, 20.0),
            "vocoder_swa": None,
        },
        ckpt_pre_swa,
    )
    ac_c, voc_c, keys_c = load_models_from_checkpoints(e2e_ckpt=str(ckpt_pre_swa))
    assert keys_c == {"acoustic_key": "ema", "vocoder_key": "vocoder_ema"}
    assert torch.allclose(next(p for p in ac_c.parameters()), torch.full_like(ac_first_fp, 2.0))
    assert torch.allclose(next(p for p in voc_c.parameters()), torch.full_like(voc_first_fp, 20.0))


def test_export_prefers_swa_separate_checkpoints_and_cli_smoke(tmp_path: Path):
    """Separate `--acoustic-ckpt` + `--vocoder-ckpt` export selects SWA weights and tolerates extra config keys."""
    ac_cfg = ACOUSTIC_PRESETS["XSR_TINY"]
    voc_cfg = VOCOS_PRESETS["VOCOS_TINY"]
    ac_base = XsrAcousticModel(ac_cfg).eval()
    voc_base = XsrVocos(voc_cfg).eval()

    ac_ckpt = tmp_path / "ac_v6.pt"
    voc_ckpt = tmp_path / "voc_v6.pt"
    ac_cfg_extra = ac_cfg.to_dict()
    ac_cfg_extra["extra_ac_meta"] = True
    ac_cfg_extra["decoder"] = {**ac_cfg_extra["decoder"], "extra_cf_meta": "ok"}

    _save_ckpt_fast(
        {
            "cfg": ac_cfg_extra,
            "model": _scaled_state_dict(ac_base, 1.0),
            "ema": _scaled_state_dict(ac_base, 2.0),
            "swa": _scaled_state_dict(ac_base, 7.0),
        },
        ac_ckpt,
    )
    _save_ckpt_fast(
        {
            "schema": "xsr.ckpt.vocoder/v6",
            "cfg": {**voc_cfg.to_dict(), "extra_voc_meta": 999, "preset": "VOCOS_TINY"},
            "model": _scaled_state_dict(voc_base, 1.0),
            "ema": _scaled_state_dict(voc_base, 2.0),
            "swa": _scaled_state_dict(voc_base, 8.0),
        },
        voc_ckpt,
    )

    out_bundle = tmp_path / "bundle_fp32"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "python" / "xsr")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "xsr.export",
            "--acoustic-ckpt",
            str(ac_ckpt),
            "--vocoder-ckpt",
            str(voc_ckpt),
            "--out",
            str(out_bundle),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "acoustic='swa'" in proc.stdout
    assert "vocoder='swa'" in proc.stdout
    assert (out_bundle / "MANIFEST.json").is_file()
    assert (out_bundle / "arch.json").is_file()
    voc_exported = load_file(str(out_bundle / "vocos.fp32.safetensors"))
    # in_conv.weight is untouched by LayerScale folding, so must be exactly 8.0 (SWA), not 2.0 (EMA)
    assert torch.allclose(voc_exported["in_conv.weight"], torch.full_like(voc_exported["in_conv.weight"], 8.0))


def test_vocos_and_acoustic_config_from_dict_safe_filtering():
    """Config deserializers ignore unknown metadata keys and preserve Track A (v5) / Track B (v6) flags."""
    v6_dict = {**VOCOS_PRESETS["NSF_VOCOS_48K_V6"].to_dict(), "unknown_meta": "drop_me", "checkpoint_step": 50000}
    v6_cfg = vocos_config_from_dict(v6_dict)
    assert isinstance(v6_cfg, VocosConfig)
    assert v6_cfg.source_true_v6 is True
    assert v6_cfg.d_model == 320 and v6_cfg.n_erb_noise == 128 and v6_cfg.lookahead_blocks == 2

    a6_dict = {**ACOUSTIC_PRESETS["XSR_V6_48K_STUDIO"].to_dict(), "extra_top": 42}
    a6_cfg = acoustic_config_from_dict(a6_dict)
    assert a6_cfg.learned_rate_elastic is True and a6_cfg.breath_timbre_dim == 4

    with pytest.raises(KeyError):
        extract_state_dict({"swa": None, "ema": {}}, ("swa", "ema"))


def test_export_bundle_schemas_track_a_v5_and_track_b_v6_and_voice_catalog(tmp_path: Path):
    """Track A emits `xsr.bundle/v5` and Track B emits `xsr.bundle/v6`, both with valid Rust `voice_catalog`."""
    def _compact_ac(preset_name: str):
        base = ACOUSTIC_PRESETS[preset_name]
        return dataclasses.replace(
            base,
            d_spk=32,
            d_up=32,
            flow_dim=32,
            flow_layers=1,
            prosody_flow_dim=32,
            bidir_clause_dim=32,
            bidir_clause_layers=1,
            clause_plan_dim=32,
            text_enc=dataclasses.replace(base.text_enc, d_model=32, n_heads=2, kv_heads=1, ffn_mult=2, n_blocks=1, d_spk=32),
            decoder=dataclasses.replace(base.decoder, d_model=32, n_heads=2, kv_heads=1, ffn_mult=2, lower_blocks=1, middle_blocks=1, final_blocks=1, d_spk=32),
        )

    def _compact_voc(preset_name: str):
        base = VOCOS_PRESETS[preset_name]
        return dataclasses.replace(base, d_model=32, ffn_mult=2, n_blocks=2)

    # 1. Auto-populated default voice_catalog satisfies Rust ArchConfig::validate on v5 & v6
    ac_v5 = XsrAcousticModel(_compact_ac("XSR_V5_48K_STUDIO")).eval()
    voc_v5 = XsrVocos(_compact_voc("NSF_VOCOS_48K_V5")).eval()
    ac_v6 = XsrAcousticModel(_compact_ac("XSR_V6_48K_STUDIO")).eval()
    voc_v6 = XsrVocos(_compact_voc("NSF_VOCOS_48K_V6")).eval()

    m_a = export_bundle(ac_v5, voc_v5, str(tmp_path / "track_a"))
    m_b = export_bundle(ac_v6, voc_v6, str(tmp_path / "track_b"))
    assert m_a["schema"] == SCHEMA_V5
    assert m_b["schema"] == SCHEMA_V6
    for sub in ("track_a", "track_b"):
        arch = json.loads((tmp_path / sub / "arch.json").read_text(encoding="utf-8"))
        vc = arch.get("voice_catalog")
        assert isinstance(vc, dict) and vc["default"] == "jenny"
        assert vc["voices"] == [{"id": "jenny", "name": "Jenny Studio", "speaker": 0}]

    # 2. Explicit custom voice_catalog is preserved verbatim
    custom_vc = {"default": "studio-f", "voices": [{"id": "studio-f", "name": "Studio Female", "speaker": 0}]}
    m_custom = export_bundle(ac_v6, voc_v6, str(tmp_path / "track_b_custom"), voice_catalog=custom_vc)
    assert m_custom["schema"] == SCHEMA_V6
    arch_c = json.loads((tmp_path / "track_b_custom" / "arch.json").read_text(encoding="utf-8"))
    assert arch_c["voice_catalog"] == custom_vc


# ---------------------------------------------------------------------------
# 2. `scripts/eval_v6_gate.py` Hardening Tests
# ---------------------------------------------------------------------------


def _make_signed_splits_v6(tmp_path: Path, *, n_test: int = 12, n_dev: int = 6, n_train: int = 10) -> tuple[Path, str, list[str]]:
    test_uids = [f"jenny_test_{i:04d}" for i in range(n_test)]
    ctrl_dev = [f"jenny_cdev_{i:04d}" for i in range(n_dev // 2)]
    msel_dev = [f"jenny_msel_{i:04d}" for i in range(n_dev - n_dev // 2)]
    train_uids = [f"jenny_train_{i:04d}" for i in range(n_train)]
    locked_test = list(test_uids) + [f"jenny_panel_{i:04d}" for i in range(4)]

    def _s_sha(xs: list[str]) -> str:
        return hashlib.sha256(("\n".join(xs) + "\n").encode("utf-8")).hexdigest()

    payload: dict[str, Any] = {
        "schema": "xsr.splits/v6",
        "splits": {
            "train": train_uids,
            "controller_dev": ctrl_dev,
            "model_select": msel_dev,
            "locked_test": locked_test,
        },
        "split_sha256": {
            "train": _s_sha(train_uids),
            "controller_dev": _s_sha(ctrl_dev),
            "model_select": _s_sha(msel_dev),
            "locked_test": _s_sha(locked_test),
        },
        "locked_test_subsets": {
            "test_153_uids": test_uids,
        },
        "excluded_cross_split_text_duplicates": [],
    }
    sha = compute_manifest_sha256(payload)
    payload["manifest_sha256"] = sha
    sp_path = tmp_path / "splits_v6.json"
    sp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return sp_path, sha, test_uids


def test_eval_v6_gate_sentinel_transfer_prefers_transfer_ratio_min(tmp_path: Path):
    """`load_sentinel_transfer_ratio` MUST prefer conservative `transfer_ratio_min` over `transfer_ratio`."""
    g_mod = _load_script("scripts/eval_v6_gate.py", "eval_v6_gate_test_sr")

    r1 = tmp_path / "sr_both.json"
    r1.write_text(json.dumps({"transfer_ratio": 0.85, "transfer_ratio_min": 0.42, "n_active": 29, "n_sentinel": 12}), encoding="utf-8")
    out1 = g_mod.load_sentinel_transfer_ratio(str(r1))
    assert out1["transfer_ratio"] == pytest.approx(0.42, abs=1e-4)
    assert out1["transfer_ratio_min"] == pytest.approx(0.42, abs=1e-4)
    assert out1["source_key"] == "transfer_ratio_min"

    r2 = tmp_path / "sr_fallback.json"
    r2.write_text(json.dumps({"transfer_ratio": 0.77, "transfer_ratio_min": None}), encoding="utf-8")
    out2 = g_mod.load_sentinel_transfer_ratio(str(r2))
    assert out2["transfer_ratio"] == pytest.approx(0.77, abs=1e-4)
    assert out2["source_key"] == "transfer_ratio"


def test_eval_v6_gate_splits_json_enforces_test153_and_blocks_leakage(tmp_path: Path):
    """Fail-closed `--splits-json` + `--splits-sha256` enforces exact `test_153_uids` and blocks train leakage."""
    g_mod = _load_script("scripts/eval_v6_gate.py", "eval_v6_gate_test_splits")
    assert "v5_studio" not in g_mod.DEFAULT_V6_CACHE_DIR
    assert "splits_v6.json" in g_mod.DEFAULT_V6_SPLITS_JSON

    sp_path, sha, test_uids = _make_signed_splits_v6(tmp_path, n_test=8, n_dev=4, n_train=6)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    # Write manifest_test in reversed order to verify canonical ordering is enforced
    (cache_dir / "manifest_test.jsonl").write_text(
        "\n".join(json.dumps({"uid": u, "text": f"Hello {u}."}) for u in reversed(test_uids)) + "\n",
        encoding="utf-8",
    )
    dev_uids = ["jenny_cdev_0000", "jenny_cdev_0001", "jenny_msel_0000", "jenny_msel_0001"]
    (cache_dir / "manifest_dev.jsonl").write_text(
        "\n".join(json.dumps({"uid": u, "text": f"Dev {u}."}) for u in dev_uids) + "\n",
        encoding="utf-8",
    )

    test_rows, dev_rows, audit = g_mod.load_v6_eval_splits_rows(
        cache_dir,
        splits_json=sp_path,
        splits_sha256=sha,
        max_test=8,
        max_dev=4,
    )
    assert [r["uid"] for r in test_rows] == test_uids
    assert [r["uid"] for r in dev_rows] == ["jenny_msel_0000", "jenny_msel_0001", "jenny_cdev_0000", "jenny_cdev_0001"]
    assert audit["enforced"] is True and audit["zero_train_leakage"] is True
    assert audit["manifest_sha256"] == sha

    # Bad --splits-sha256 fails closed
    with pytest.raises(ValueError, match="splits-sha256 mismatch"):
        g_mod.load_v6_eval_splits_rows(cache_dir, splits_json=sp_path, splits_sha256="0" * 64)

    # Empty --splits-json without --allow-unsplit-smoke fails closed
    with pytest.raises(ValueError, match="Fail-closed"):
        g_mod.load_v6_eval_splits_rows(cache_dir, splits_json="", allow_unsplit_smoke=False)

    # Leaked training UID in manifest_test.jsonl (stale v5 cache!) fails closed
    leaked_cache = tmp_path / "cache_leaked"
    leaked_cache.mkdir()
    (leaked_cache / "manifest_test.jsonl").write_text(
        "\n".join(json.dumps({"uid": u, "text": "x"}) for u in [*test_uids, "jenny_train_0000"]) + "\n",
        encoding="utf-8",
    )
    (leaked_cache / "manifest_dev.jsonl").write_text((cache_dir / "manifest_dev.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="leaked train/excluded UID"):
        g_mod.load_v6_eval_splits_rows(leaked_cache, splits_json=sp_path, splits_sha256=sha)


def test_eval_v6_gate_load_v3_superloss_receipt(tmp_path: Path):
    """`load_v3_superloss_receipt` parses /v3 composite, held-out sub-score, CIs, sentinel, and energy."""
    g_mod = _load_script("scripts/eval_v6_gate.py", "eval_v6_gate_test_v3")
    rcpt = tmp_path / "v3_receipt.json"
    rcpt.write_text(
        json.dumps(
            {
                "schema_version": "xsr.tts_benchmark_entry/v6",
                "engine_id": "xsr_v6_0_0_int8",
                "v6_super_loss": {
                    "formula_version": "xsr.hpl_v6_superloss/v3",
                    "formula_version_sha256": "a" * 64,
                    "composite_score": 0.1942,
                    "composite_ci95": [0.181, 0.209],
                    "heldout_composite_score": 0.145,
                    "heldout_ci95": [0.132, 0.158],
                    "term_breakdown": {"term_tile": 0.01},
                },
                "anti_goodhart_sentinel": {
                    "excluded_from_training_target": True,
                    "sentinel_version": "sentinel_common_v6",
                    "frozen_sentinel_p_human": 0.342,
                    "sentinel_eval_protocol": "strict_unseen_full_ensemble",
                    "sentinel_out_of_sample": True,
                },
                "economics": {"energy_mj_per_audio_sec": 62.5},
            }
        ),
        encoding="utf-8",
    )
    parsed = g_mod.load_v3_superloss_receipt(str(rcpt))
    assert parsed is not None
    assert parsed["is_v3"] is True
    assert parsed["composite_score"] == pytest.approx(0.1942)
    assert parsed["composite_ci95"] == [0.181, 0.209]
    assert parsed["heldout_composite_score"] == pytest.approx(0.145)
    assert parsed["receipt_sentinel_p_human"] == pytest.approx(0.342)
    assert parsed["joules_per_audio_sec_modelled"] == pytest.approx(0.0625)


# ---------------------------------------------------------------------------
# 3. `scripts/certify_v6_release.py` LDD, 4-Way Parity, RT-23, & Jepson Rule
# ---------------------------------------------------------------------------


def test_certify_ldd_zero_python_onnx_blas_audit(tmp_path: Path):
    """LDD parser passes pure-Rust system libs and fails on Python, ONNX, BLAS, CUDA, or script wrappers."""
    c_mod = _load_script("scripts/certify_v6_release.py", "certify_v6_test_ldd")

    clean_ldd = (
        "\tlinux-vdso.so.1 (0x00007ffc568cb000)\n"
        "\tlibgcc_s.so.1 => /lib/x86_64-linux-gnu/libgcc_s.so.1 (0x000079ca27ed9000)\n"
        "\tlibm.so.6 => /lib/x86_64-linux-gnu/libm.so.6 (0x000079ca27df0000)\n"
        "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x000079ca27a00000)\n"
        "\t/lib64/ld-linux-x86-64.so.2 (0x000079ca28168000)\n"
    )
    ok = c_mod.parse_ldd_dependencies(clean_ldd)
    assert ok["pass"] is True and ok["zero_python_onnx_blas"] is True and ok["forbidden_violations"] == []

    static_ok = c_mod.parse_ldd_dependencies("\tstatically linked\n")
    assert static_ok["pass"] is True and static_ok["statically_linked"] is True

    script_fail = c_mod.parse_ldd_dependencies("\tnot a dynamic executable\n")
    assert script_fail["pass"] is False

    for bad_lib, expected_cat in (
        ("libpython3.11.so.1.0 => /usr/lib/libpython3.11.so.1.0 (0x1)", "python"),
        ("libonnxruntime.so.1.18 => /opt/libonnxruntime.so.1.18 (0x1)", "onnx"),
        ("libopenblas.so.0 => /usr/lib/libopenblas.so.0 (0x1)", "blas_lapack_omp"),
        ("libmkl_rt.so => /opt/intel/libmkl_rt.so (0x1)", "blas_lapack_omp"),
        ("libcudart.so.12 => /usr/local/cuda/lib64/libcudart.so.12 (0x1)", "cuda_gpu"),
    ):
        bad = c_mod.parse_ldd_dependencies(clean_ldd + f"\t{bad_lib}\n")
        assert bad["pass"] is False
        assert any(v["category"] == expected_cat for v in bad["forbidden_violations"])

    # Real wrapper script must fail native-binary magic check immediately
    fake_script = tmp_path / "fake_xsr.sh"
    fake_script.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    fake_script.chmod(0o755)
    script_audit = c_mod.audit_binary_dependencies(fake_script)
    assert script_audit["pass"] is False and script_audit["is_native_binary"] is False

    # Real clean system ELF binary passes ldd audit
    if Path("/bin/true").is_file():
        true_audit = c_mod.audit_binary_dependencies("/bin/true")
        assert true_audit["pass"] is True and true_audit["is_native_binary"] is True


def test_certify_4way_0ulp_parity_and_rt23_vnni_zen2_disclosure():
    """4-way 0-ULP SHA-256 parity logic + accurate RT-23 VNNI opt-in/unverified disclosure on Zen 2."""
    c_mod = _load_script("scripts/certify_v6_release.py", "certify_v6_test_parity")
    h = "a1b2c3d4" * 8
    h_diff = "f1b2c3d4" * 8

    vnni_zen2 = c_mod.detect_vnni_rt23_status(
        host_arch="x86_64",
        cpu_model="AMD Ryzen Threadripper PRO 3995WX 64-Cores",
        cpu_flags={"avx2", "fma", "sse4_2"},
        env_enable_vnni=None,
    )
    assert vnni_zen2["rt23_id"] == "RT-23"
    assert vnni_zen2["vnni_default_off"] is True
    assert vnni_zen2["host_supports_avx512_vnni"] is False
    assert vnni_zen2["vnni_0ulp_verified"] is False
    assert "XSR_ENABLE_VNNI=1" in vnni_zen2["note"]

    # Full 4-way match
    p4 = c_mod.evaluate_4way_parity_hashes(
        avx2_sha256=h, neon_sha256=h, scalar_sha256=h, streaming_sha256=h,
        require_all_4_legs=True, vnni_rt23=vnni_zen2,
    )
    assert p4["pass"] is True and p4["all_4_legs_verified"] is True
    assert p4["parity_scope"] == "full_4way_avx2_neon_scalar_streaming"

    # Local 3-way on x86_64 (NEON not supplied)
    p3 = c_mod.evaluate_4way_parity_hashes(
        avx2_sha256=h, neon_sha256=None, scalar_sha256=h, streaming_sha256=h,
        require_all_4_legs=False, vnni_rt23=vnni_zen2,
    )
    assert p3["pass"] is True and p3["all_4_legs_verified"] is False
    assert p3["missing_legs"] == ["neon"]

    # Strict 4-way required fails when NEON missing
    p3_strict = c_mod.evaluate_4way_parity_hashes(
        avx2_sha256=h, neon_sha256=None, scalar_sha256=h, streaming_sha256=h,
        require_all_4_legs=True, vnni_rt23=vnni_zen2,
    )
    assert p3_strict["pass"] is False

    # Any 1-leg SHA-256 mismatch fails closed
    p_bad = c_mod.evaluate_4way_parity_hashes(
        avx2_sha256=h, neon_sha256=h_diff, scalar_sha256=h, streaming_sha256=h,
        require_all_4_legs=False, vnni_rt23=vnni_zen2,
    )
    assert p_bad["pass"] is False and p_bad["all_present_legs_match"] is False


def test_jepson_decision_rule_track_a_vs_track_b_matrix():
    """Exhaustively test Jepson's decision rule: hard gates -> /v3 Super-Loss (non-overlapping CI) -> lowest J/audio-s."""
    c_mod = _load_script("scripts/certify_v6_release.py", "certify_v6_test_jepson")

    def _cand(track_id, eid, *, ok=True, sl=0.20, ci=(0.18, 0.22), j=0.060, fv="xsr.hpl_v6_superloss/v3", failed=None):
        return c_mod.build_track_candidate_summary(
            track_id=track_id,
            engine_id=eid,
            hard_gates_pass=ok,
            v3_composite_score=sl,
            v3_composite_ci95=list(ci) if ci is not None else None,
            v3_heldout_score=0.14,
            v3_formula_version=fv,
            sentinel_p_human=0.31,
            joules_per_audio_s=j,
            failed_gates=failed,
        )

    # 1. Both fail hard gates -> HOLD
    d1 = c_mod.decide_release_winner(
        _cand("track_a", "xsr_v6_0_0_trackA_int8", ok=False, failed=["eval_v6_gate.pass"]),
        _cand("track_b", "xsr_v6_0_0_int8", ok=False, failed=["rust.parity_4way_0ulp"]),
        require_v5_baseline=False,
        require_paired_composite=False,
    )
    assert d1["ship_ready"] is False and d1["winner_engine_id"] is None and d1["stage"] == "hard_gate_rejection"

    # 2. Sole hard-gate pass (Track A only)
    d2 = c_mod.decide_release_winner(
        _cand("track_a", "xsr_v6_0_0_trackA_int8", ok=True, sl=0.25, ci=(0.23, 0.27)),
        _cand("track_b", "xsr_v6_0_0_int8", ok=False, sl=0.15, ci=(0.14, 0.16), failed=["eval_v6_gate.pass"]),
        require_v5_baseline=False,
        require_paired_composite=False,
    )
    assert d2["ship_ready"] is True and d2["winner_engine_id"] == "xsr_v6_0_0_trackA_int8" and d2["stage"] == "sole_hard_gate_pass"

    # 3. Sole hard-gate pass (Track B only)
    d3 = c_mod.decide_release_winner(
        _cand("track_a", "xsr_v6_0_0_trackA_int8", ok=False, failed=["rust.xsr_verify"]),
        _cand("track_b", "xsr_v6_0_0_int8", ok=True, sl=0.21, ci=(0.19, 0.23)),
        require_v5_baseline=False,
        require_paired_composite=False,
    )
    assert d3["ship_ready"] is True and d3["winner_engine_id"] == "xsr_v6_0_0_int8" and d3["stage"] == "sole_hard_gate_pass"

    # 4. Non-overlapping CIs: Track B wins on lower /v3 Super-Loss even with higher J/audio-s
    d4 = c_mod.decide_release_winner(
        _cand("track_a", "xsr_v6_0_0_trackA_int8", sl=0.26, ci=(0.24, 0.28), j=0.045),
        _cand("track_b", "xsr_v6_0_0_int8", sl=0.18, ci=(0.16, 0.20), j=0.072),
        require_v5_baseline=False,
        require_paired_composite=False,
    )
    assert d4["ship_ready"] is True and d4["winner_engine_id"] == "xsr_v6_0_0_int8"
    assert d4["stage"] == "v3_superloss_non_overlapping_ci" and d4["ci_overlap"] is False

    # 5. Non-overlapping CIs: Track A wins on lower /v3 Super-Loss
    d5 = c_mod.decide_release_winner(
        _cand("track_a", "xsr_v6_0_0_trackA_int8", sl=0.17, ci=(0.15, 0.19), j=0.080),
        _cand("track_b", "xsr_v6_0_0_int8", sl=0.24, ci=(0.22, 0.26), j=0.050),
        require_v5_baseline=False,
        require_paired_composite=False,
    )
    assert d5["ship_ready"] is True and d5["winner_engine_id"] == "xsr_v6_0_0_trackA_int8"
    assert d5["stage"] == "v3_superloss_non_overlapping_ci" and d5["ci_overlap"] is False

    # 6. Overlapping CIs -> tie-break by lowest measured J/audio-s (Track A lower energy wins!)
    d6 = c_mod.decide_release_winner(
        _cand("track_a", "xsr_v6_0_0_trackA_int8", sl=0.215, ci=(0.195, 0.235), j=0.052),
        _cand("track_b", "xsr_v6_0_0_int8", sl=0.205, ci=(0.185, 0.225), j=0.068),
        require_v5_baseline=False,
        require_paired_composite=False,
    )
    assert d6["ship_ready"] is True and d6["winner_engine_id"] == "xsr_v6_0_0_trackA_int8"
    assert d6["stage"] == "ci_overlap_tiebreak_lowest_joules_per_audio_s" and d6["ci_overlap"] is True

    # 7. Overlapping CIs -> tie-break by lowest measured J/audio-s (Track B lower energy wins!)
    d7 = c_mod.decide_release_winner(
        _cand("track_a", "xsr_v6_0_0_trackA_int8", sl=0.205, ci=(0.185, 0.225), j=0.064),
        _cand("track_b", "xsr_v6_0_0_int8", sl=0.212, ci=(0.192, 0.232), j=0.049),
        require_v5_baseline=False,
        require_paired_composite=False,
    )
    assert d7["ship_ready"] is True and d7["winner_engine_id"] == "xsr_v6_0_0_int8"
    assert d7["stage"] == "ci_overlap_tiebreak_lowest_joules_per_audio_s" and d7["ci_overlap"] is True

    # 8. Overlapping CIs + missing energy -> fail-closed HOLD
    d8 = c_mod.decide_release_winner(
        _cand("track_a", "xsr_v6_0_0_trackA_int8", sl=0.21, ci=(0.19, 0.23), j=None),
        _cand("track_b", "xsr_v6_0_0_int8", sl=0.20, ci=(0.18, 0.22), j=0.055),
        require_v5_baseline=False,
        require_paired_composite=False,
    )
    assert d8["ship_ready"] is False and d8["stage"] == "ci_overlap_missing_energy_fail_closed"

    # 9. Missing composite_ci95 -> fail-closed HOLD (RT-22)
    d9 = c_mod.decide_release_winner(
        _cand("track_a", "xsr_v6_0_0_trackA_int8", sl=0.21, ci=None, j=0.050),
        _cand("track_b", "xsr_v6_0_0_int8", sl=0.20, ci=(0.18, 0.22), j=0.055),
        require_v5_baseline=False,
        require_paired_composite=False,
    )
    assert d9["ship_ready"] is False and d9["stage"] == "missing_ci95_fail_closed"

    # 10. Non-/v3 formula version rejected from hard-gate eligibility
    d10 = c_mod.decide_release_winner(
        _cand("track_a", "xsr_v6_0_0_trackA_int8", sl=0.10, ci=(0.09, 0.11), fv="xsr.hpl_v6_superloss/v2"),
        _cand("track_b", "xsr_v6_0_0_int8", sl=0.20, ci=(0.18, 0.22), fv="xsr.hpl_v6_superloss/v3"),
        require_v5_baseline=False,
        require_paired_composite=False,
    )
    assert d10["ship_ready"] is True and d10["winner_engine_id"] == "xsr_v6_0_0_int8"
    assert d10["stage"] == "sole_hard_gate_pass"


def test_certify_v6_release_cli_smoke_emits_report_json(tmp_path: Path):
    """End-to-end CLI smoke test of `scripts/certify_v6_release.py` emitting `certify_v6_release_report.json`."""
    bin_path = Path("/bin/true")
    if not bin_path.is_file():
        pytest.skip("/bin/true unavailable on platform")

    def _write_receipts(
        prefix: str,
        engine_id: str,
        sl: float,
        ci: list[float],
        energy_mj: float,
        gate_pass: bool = True,
        eval_split: str = "model_select",
    ):
        v3_p = tmp_path / f"{prefix}_v3.json"
        v3_p.write_text(
            json.dumps(
                {
                    "schema_version": "xsr.tts_benchmark_entry/v6",
                    "engine_id": engine_id,
                    "eval_split": eval_split,
                    "v6_super_loss": {
                        "formula_version": "xsr.hpl_v6_superloss/v3",
                        "formula_version_sha256": "b" * 64,
                        "composite_score": sl,
                        "composite_ci95": ci,
                        "heldout_composite_score": round(sl * 0.8, 4),
                        "heldout_ci95": [round(ci[0] * 0.8, 4), round(ci[1] * 0.8, 4)],
                        "term_breakdown": {"term_tile": 0.01},
                    },
                    "anti_goodhart_sentinel": {
                        "excluded_from_training_target": True,
                        "sentinel_version": "sentinel_common_v6",
                        "frozen_sentinel_p_human": 0.35,
                        "sentinel_eval_protocol": "strict_unseen_full_ensemble",
                        "sentinel_out_of_sample": True,
                    },
                    "economics": {"energy_mj_per_audio_sec": energy_mj},
                }
            ),
            encoding="utf-8",
        )
        gate_p = tmp_path / f"{prefix}_gate.json"
        gate_p.write_text(
            json.dumps(
                {
                    "schema": "xsr.hsi/v6",
                    "pass": gate_pass,
                    "eval_split": eval_split,
                    "gates": [{"gate": "rust.xsr_verify", "status": "PASS" if gate_pass else "FAIL"}],
                }
            ),
            encoding="utf-8",
        )
        return v3_p, gate_p

    a_v3, a_gate = _write_receipts("a", "xsr_v6_0_0_trackA_int8", 0.210, [0.195, 0.225], 54.0, gate_pass=True)
    b_v3, b_gate = _write_receipts("b", "xsr_v6_0_0_int8", 0.205, [0.190, 0.220], 68.0, gate_pass=True)
    v5_ms_v3, _ = _write_receipts("v5_ms", "xsr_v5_0_0_int8", 0.320, [0.305, 0.335], 58.0, gate_pass=True)
    win_lt_v3, win_lt_gate = _write_receipts(
        "win_lt", "xsr_v6_0_0_trackA_int8", 0.212, [0.198, 0.226], 54.0, gate_pass=True, eval_split="locked_test"
    )
    v5_lt_v3, _ = _write_receipts(
        "v5_lt", "xsr_v5_0_0_int8", 0.321, [0.307, 0.335], 58.0, gate_pass=True, eval_split="locked_test"
    )
    parity_hash = "9" * 64
    out_dir = tmp_path / "cert_out"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "python" / "xsr")
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "certify_v6_release.py"),
            "--xsr-bin", str(bin_path),
            "--out-dir", str(out_dir),
            "--skip-live-binary-checks",
            "--track-a-v3-receipt", str(a_v3),
            "--track-a-gate-receipt", str(a_gate),
            "--track-a-avx2-sha256", parity_hash,
            "--track-a-neon-sha256", parity_hash,
            "--track-b-v3-receipt", str(b_v3),
            "--track-b-gate-receipt", str(b_gate),
            "--track-b-avx2-sha256", parity_hash,
            "--track-b-neon-sha256", parity_hash,
            "--v5-model-select-v3-receipt", str(v5_ms_v3),
            "--allow-unpaired-smoke",
            "--winner-locked-test-gate-receipt", str(win_lt_gate),
            "--winner-locked-test-v3-receipt", str(win_lt_v3),
            "--v5-locked-test-v3-receipt", str(v5_lt_v3),
            "--require-4way-cross-arch",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    rep_path = out_dir / "certify_v6_release_report.json"
    assert rep_path.is_file()
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["schema"] == "xsr.certify_v6_release/v1"
    assert rep["xsr_bin"]["ldd_audit"]["pass"] is True
    assert rep["rt23_vnni_status"]["rt23_id"] == "RT-23"
    assert rep["decision"]["ship_ready"] is True
    assert rep["decision"]["selection_eval_split"] == "model_select"
    # Overlapping CIs ([0.195,0.225] vs [0.190,0.220]) -> Track A wins on lower 0.054 vs 0.068 J/audio-s!
    assert rep["decision"]["winner_engine_id"] == "xsr_v6_0_0_trackA_int8"
    assert rep["decision"]["stage"] == "ci_overlap_tiebreak_lowest_joules_per_audio_s"
    # RT-52 order of operations provenance: selection receipt sha & timestamp precede one-shot locked_test
    ooo = rep["order_of_operations"]
    assert ooo["selection_receipt_sha256"] and len(ooo["selection_receipt_sha256"]) == 64
    assert ooo["selection_precedes_locked_test"] is True
    assert ooo["locked_test_evaluated_winner_only"] is True
    assert rep["winner_locked_test_report"]["winner_engine_id"] == "xsr_v6_0_0_trackA_int8"
    assert rep["winner_locked_test_report"]["delta_vs_v5"]["composite_delta"] < 0.0

    # RT-52 negative CLI test: feeding locked_test receipts into Track A/B selection MUST fail closed (rc=1)!
    bad_a_v3, bad_a_gate = _write_receipts(
        "bad_a", "xsr_v6_0_0_trackA_int8", 0.210, [0.195, 0.225], 54.0, gate_pass=True, eval_split="locked_test"
    )
    bad_out = tmp_path / "cert_out_bad"
    proc_bad = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "certify_v6_release.py"),
            "--xsr-bin", str(bin_path),
            "--out-dir", str(bad_out),
            "--skip-live-binary-checks",
            "--track-a-v3-receipt", str(bad_a_v3),
            "--track-a-gate-receipt", str(bad_a_gate),
            "--track-a-avx2-sha256", parity_hash,
            "--track-a-neon-sha256", parity_hash,
            "--track-b-v3-receipt", str(b_v3),
            "--track-b-gate-receipt", str(b_gate),
            "--track-b-avx2-sha256", parity_hash,
            "--track-b-neon-sha256", parity_hash,
            "--require-4way-cross-arch",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_bad.returncode == 1
    bad_rep = json.loads((bad_out / "certify_v6_release_report.json").read_text(encoding="utf-8"))
    assert bad_rep["decision"]["ship_ready"] is False
    assert bad_rep["decision"]["stage"] == "rt52_invalid_eval_split_fail_closed"


def test_rt52_load_v6_eval_splits_model_select_disjoint_from_locked_test(tmp_path: Path):
    """RT-52: `load_v6_eval_splits_rows(..., subset='model_select')` loads model_select UIDs disjoint from test_153."""
    g_mod = _load_script("scripts/eval_v6_gate.py", "eval_v6_gate_test_rt52_splits")
    train_uids = [f"jenny_train_{i:04d}" for i in range(10)]
    ms_uids = [f"jenny_ms_{i:04d}" for i in range(6)]
    cdev_uids = [f"jenny_cdev_{i:04d}" for i in range(4)]
    test_uids = [f"jenny_test_{i:04d}" for i in range(5)]

    payload = {
        "schema": "xsr.splits/v6",
        "splits": {
            "train": train_uids,
            "model_select": ms_uids,
            "controller_dev": cdev_uids,
            "locked_test": test_uids,
        },
        "locked_test_subsets": {"test_153_uids": test_uids},
        "excluded_cross_split_text_duplicates": [],
    }
    sha = compute_manifest_sha256(payload)
    payload["manifest_sha256"] = sha
    sp_path = tmp_path / "splits_v6.json"
    sp_path.write_text(json.dumps(payload), encoding="utf-8")

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "manifest_test.jsonl").write_text(
        "\n".join(json.dumps({"uid": u, "text": f"t {u}"}) for u in test_uids) + "\n",
        encoding="utf-8",
    )
    (cache_dir / "manifest_dev.jsonl").write_text(
        "\n".join(json.dumps({"uid": u, "text": f"d {u}"}) for u in [*ms_uids, *cdev_uids]) + "\n",
        encoding="utf-8",
    )

    ms_rows, dev_rows, audit = g_mod.load_v6_eval_splits_rows(
        cache_dir, splits_json=sp_path, splits_sha256=sha, subset="model_select", max_test=118
    )
    assert [r["uid"] for r in ms_rows] == ms_uids
    assert set(r["uid"] for r in ms_rows).isdisjoint(set(test_uids))
    assert audit["eval_split"] == "model_select"
    assert audit["disjoint_from_locked_test"] is True
    assert audit["test_153_selected"] == 0
    assert len(dev_rows) == len(ms_uids) + len(cdev_uids)

    # Unsupported subset fails closed
    with pytest.raises(ValueError, match="unsupported eval subset"):
        g_mod.load_v6_eval_splits_rows(cache_dir, splits_json=sp_path, splits_sha256=sha, subset="train")


def test_rt52_decide_release_winner_refuses_non_model_select_and_heldout_regression():
    """RT-52: `decide_release_winner` refuses non-`model_select` inputs AND rejects held-out regression vs v5."""
    c_mod = _load_script("scripts/certify_v6_release.py", "certify_v6_test_rt52_dec")

    def _cand(track_id, eid, *, split="model_select", sl=0.20, ci=(0.18, 0.22), ho=0.14, ho_ci=(0.13, 0.15), j=0.060):
        return c_mod.build_track_candidate_summary(
            track_id=track_id,
            engine_id=eid,
            hard_gates_pass=True,
            v3_composite_score=sl,
            v3_composite_ci95=list(ci),
            v3_heldout_score=ho,
            v3_heldout_ci95=list(ho_ci) if ho_ci is not None else None,
            eval_split=split,
            sentinel_p_human=0.35,
            joules_per_audio_s=j,
        )

    # 1. Refuses locked_test, test_153, empty, or None eval_split
    for bad_split in ("locked_test", "test_153", "", None):
        res = c_mod.decide_release_winner(
            _cand("track_a", "xsr_v6_0_0_trackA_int8", split=bad_split),
            _cand("track_b", "xsr_v6_0_0_int8", split="model_select"),
        )
        assert res["ship_ready"] is False
        assert res["stage"] == "rt52_invalid_eval_split_fail_closed"

    # 2. Held-out regression beyond v5 95% CI fails hard gate even if composite won!
    # v5 held-out CI = [0.12, 0.15]; Track B composite=0.14 (wins!) but held-out CI=[0.17, 0.20] > 0.15!
    res_ho = c_mod.decide_release_winner(
        _cand("track_a", "xsr_v6_0_0_trackA_int8", sl=0.22, ci=(0.20, 0.24), ho=0.135, ho_ci=(0.120, 0.150)),
        _cand("track_b", "xsr_v6_0_0_int8", sl=0.14, ci=(0.12, 0.16), ho=0.185, ho_ci=(0.170, 0.200)),
        v5_heldout_score=0.135,
        v5_heldout_ci95=[0.120, 0.150],
    )
    assert res_ho["ship_ready"] is True
    assert res_ho["winner_engine_id"] == "xsr_v6_0_0_trackA_int8"
    assert res_ho["stage"] == "sole_hard_gate_pass"

    # 3. Both regress held-out vs v5 -> fail-closed HOLD!
    res_both_bad = c_mod.decide_release_winner(
        _cand("track_a", "xsr_v6_0_0_trackA_int8", sl=0.15, ci=(0.13, 0.17), ho=0.19, ho_ci=(0.17, 0.21)),
        _cand("track_b", "xsr_v6_0_0_int8", sl=0.14, ci=(0.12, 0.16), ho=0.18, ho_ci=(0.16, 0.20)),
        v5_heldout_score=0.135,
        v5_heldout_ci95=[0.120, 0.150],
    )
    assert res_both_bad["ship_ready"] is False
    assert res_both_bad["stage"] == "hard_gate_rejection"

    # 4. Missing held-out CI when v5 baseline supplied -> fail-closed!
    res_no_ci = c_mod.decide_release_winner(
        _cand("track_a", "xsr_v6_0_0_trackA_int8", sl=0.15, ci=(0.13, 0.17), ho=0.13, ho_ci=None),
        _cand("track_b", "xsr_v6_0_0_int8", sl=0.14, ci=(0.12, 0.16), ho=0.13, ho_ci=None),
        v5_heldout_score=0.135,
        v5_heldout_ci95=[0.120, 0.150],
    )
    assert res_no_ci["ship_ready"] is False
    assert res_no_ci["stage"] == "hard_gate_rejection"


def test_rt57_fail_closed_missing_v5_baseline_and_paired_clip_bootstrap():
    """RT-57: release path fails closed without v5 baseline; paired clip bootstrap catches subtle regression & separates tracks."""
    c_mod = _load_script("scripts/certify_v6_release.py", "certify_v6_test_rt57")

    def _cand(track_id, eid, *, sl=0.20, ci=(0.16, 0.24), ho=0.14, ho_ci=(0.10, 0.18), j=0.060):
        return c_mod.build_track_candidate_summary(
            track_id=track_id,
            engine_id=eid,
            hard_gates_pass=True,
            v3_composite_score=sl,
            v3_composite_ci95=list(ci),
            v3_heldout_score=ho,
            v3_heldout_ci95=list(ho_ci),
            eval_split="model_select",
            sentinel_p_human=0.35,
            joules_per_audio_s=j,
        )

    # 1. Default require_v5_baseline=True FAILS CLOSED when v5 baseline is omitted!
    d_no_v5 = c_mod.decide_release_winner(
        _cand("track_a", "xsr_v6_0_0_trackA_int8"),
        _cand("track_b", "xsr_v6_0_0_int8"),
    )
    assert d_no_v5["ship_ready"] is False
    assert d_no_v5["stage"] == "hard_gate_rejection"
    assert any("missing_v5_heldout_baseline_fail_closed" in g for g in d_no_v5["comparison_table"][0]["failed_gates"])

    # 2. Paired clip-level bootstrap catches a consistent +0.018 held-out regression on Track B
    #    even though marginal CIs ([0.10,0.18] vs [0.118,0.198]) heavily overlap!
    base = [0.08 + 0.004 * i for i in range(30)]  # wide clip-to-clip variance
    v5_clips = [
        {"uid": f"ms_{i:03d}", "heldout_score": base[i], "composite_score": base[i] + 0.15, "utmos": 4.42, "wer_edits": 1, "wer_ref_words": 50, "tile_pct": 28.0}
        for i in range(30)
    ]
    a_clips = [
        {"uid": f"ms_{i:03d}", "heldout_score": base[i] - 0.005, "composite_score": base[i] + 0.08, "utmos": 4.44, "wer_edits": 1, "wer_ref_words": 50, "tile_pct": 27.5}
        for i in range(30)
    ]
    b_clips_reg = [
        {"uid": f"ms_{i:03d}", "heldout_score": base[i] + 0.018, "composite_score": base[i] + 0.04, "utmos": 4.44, "wer_edits": 1, "wer_ref_words": 50, "tile_pct": 27.5}
        for i in range(30)
    ]

    d_paired_ho = c_mod.decide_release_winner(
        _cand("track_a", "xsr_v6_0_0_trackA_int8", sl=0.22, ci=(0.18, 0.26), ho=0.135, ho_ci=(0.10, 0.17), j=0.055),
        _cand("track_b", "xsr_v6_0_0_int8", sl=0.18, ci=(0.14, 0.22), ho=0.158, ho_ci=(0.12, 0.19), j=0.068),
        v5_heldout_score=0.140,
        v5_heldout_ci95=[0.10, 0.18],
        track_a_heldout_clips=a_clips,
        track_b_heldout_clips=b_clips_reg,
        v5_heldout_clips=v5_clips,
        track_a_composite_clips=a_clips,
        track_b_composite_clips=b_clips_reg,
    )
    assert d_paired_ho["ship_ready"] is True
    assert d_paired_ho["winner_engine_id"] == "xsr_v6_0_0_trackA_int8"
    assert d_paired_ho["stage"] == "sole_hard_gate_pass"
    b_ho = d_paired_ho["comparison_table"][1]["heldout_non_regression_vs_v5"]
    assert b_ho["method"] == "paired_clip_bootstrap_delta"
    assert b_ho["pass"] is False and b_ho["paired_delta_ci95"][0] > 0.0

    # 3. Paired A-vs-B composite bootstrap separates Track B (consistently -0.020 better per clip)
    #    even when marginal CIs overlap AND Track A has lower energy!
    b_clips_good = [
        {"uid": f"ms_{i:03d}", "heldout_score": base[i] - 0.008, "composite_score": base[i] + 0.06, "utmos": 4.46, "wer_edits": 1, "wer_ref_words": 50, "tile_pct": 27.0}
        for i in range(30)
    ]
    d_paired_comp = c_mod.decide_release_winner(
        _cand("track_a", "xsr_v6_0_0_trackA_int8", sl=0.22, ci=(0.18, 0.26), ho=0.135, ho_ci=(0.10, 0.17), j=0.045),
        _cand("track_b", "xsr_v6_0_0_int8", sl=0.20, ci=(0.16, 0.24), ho=0.132, ho_ci=(0.10, 0.17), j=0.075),
        v5_heldout_score=0.140,
        v5_heldout_ci95=[0.10, 0.18],
        track_a_heldout_clips=a_clips,
        track_b_heldout_clips=b_clips_good,
        v5_heldout_clips=v5_clips,
        track_a_composite_clips=a_clips,
        track_b_composite_clips=b_clips_good,
    )
    assert d_paired_comp["ship_ready"] is True
    assert d_paired_comp["winner_engine_id"] == "xsr_v6_0_0_int8"
    assert d_paired_comp["stage"] == "v3_superloss_paired_delta_ci"
    assert d_paired_comp["paired_composite_delta_b_minus_a"]["ci95"][1] < 0.0

    # 4. Pooled stat_fn (like pooled tile + MOS + WER) & UID mismatch fail-closed
    pooled = c_mod.compute_paired_bootstrap_delta_ci(
        b_clips_good,
        v5_clips,
        pooled_stat_fn=lambda rows: sum(r["heldout_score"] for r in rows) / len(rows),
    )
    assert pooled["strictly_negative"] is True and pooled["n_clips"] == 30
    with pytest.raises(ValueError, match="UID mismatch"):
        c_mod.compute_paired_bootstrap_delta_ci(a_clips[:-1], v5_clips)

    # 5. RT-57 follow-up 1: default require_paired_composite=True FAILS CLOSED when paired A/B clips omitted!
    d_unpaired = c_mod.decide_release_winner(
        _cand("track_a", "xsr_v6_0_0_trackA_int8", sl=0.22, ci=(0.18, 0.26), ho=0.135, ho_ci=(0.10, 0.17)),
        _cand("track_b", "xsr_v6_0_0_int8", sl=0.20, ci=(0.16, 0.24), ho=0.132, ho_ci=(0.10, 0.17)),
        v5_heldout_score=0.140,
        v5_heldout_ci95=[0.10, 0.18],
    )
    assert d_unpaired["ship_ready"] is False
    assert d_unpaired["stage"] == "rt57_missing_paired_composite_fail_closed"

    # 6. RT-57 follow-up 2: `_align_paired_clip_records` preserves canonical receipt order (NOT alphabetical sort!)
    uids_order, _, _ = c_mod._align_paired_clip_records(
        [{"uid": "z_last", "score": 1.0}, {"uid": "a_first", "score": 2.0}, {"uid": "m_mid", "score": 3.0}],
        [{"uid": "a_first", "score": 2.0}, {"uid": "m_mid", "score": 3.0}, {"uid": "z_last", "score": 1.0}],
    )
    assert uids_order == ["z_last", "a_first", "m_mid"]


def test_rt58a_raw_heldout_non_regression_catches_hinge_saturated_utmos_drop():
    """RT-58(a): even when both cand and v5 have heldout_score==0.0 (hinge saturated), raw UTMOS/WER/tile regression fails."""
    c_mod = _load_script("scripts/certify_v6_release.py", "certify_v6_test_rt58a")
    v5_raw = [{"uid": f"u{i:02d}", "heldout_score": 0.0, "utmos": 4.48, "wer_pct": 1.2, "tile_pct": 25.0} for i in range(30)]
    cand_bad_utmos = [{"uid": f"u{i:02d}", "heldout_score": 0.0, "utmos": 4.38, "wer_pct": 1.2, "tile_pct": 25.0} for i in range(30)]
    cand_good = [{"uid": f"u{i:02d}", "heldout_score": 0.0, "utmos": 4.49, "wer_pct": 1.1, "tile_pct": 24.5} for i in range(30)]

    bad = c_mod.check_heldout_non_regression(0.0, [0.0, 0.0], 0.0, [0.0, 0.0], cand_heldout_clips=cand_bad_utmos, v5_heldout_clips=v5_raw)
    assert bad["pass"] is False
    assert bad["reason"].startswith("rt58a_raw_heldout_regression:utmos")

    good = c_mod.check_heldout_non_regression(0.0, [0.0, 0.0], 0.0, [0.0, 0.0], cand_heldout_clips=cand_good, v5_heldout_clips=v5_raw)
    assert good["pass"] is True
    assert good["raw_heldout_non_regression"]["checked"] is True


def test_rt59_audit_noise_integrity_refuses_scalar_fallback_with_rho_step_up():
    """RT-59 follow-up: certifier refuses scalar_fallback if any refresh stepped rho up."""
    c_mod = _load_script("scripts/certify_v6_release.py", "certify_v6_test_rt59")
    rc_bad = {"audit_noise": {"mode": "scalar_fallback", "rho_policy": "hold_undefined"}}
    rc_ok = {"audit_noise": {"mode": "noise"}}
    hist_up = [{"step": 500, "rho_before": 0.05, "rho_after": 0.10, "rho_action": "step_up"}]
    hist_hold = [{"step": 500, "rho_before": 0.05, "rho_after": 0.05, "rho_action": "hold_no_transfer_evidence"}]

    assert c_mod.check_audit_noise_integrity(rc_bad, hist_up)["pass"] is False
    assert c_mod.check_audit_noise_integrity(rc_bad, hist_hold)["pass"] is True
    assert c_mod.check_audit_noise_integrity(rc_ok, hist_up)["pass"] is True


def test_rt61_raw_missing_fails_closed_pooled_wer_and_system_draws():
    """RT-61: (2) missing raw inputs fail closed, (3) WER uses pooled Σedits/Σref, (4) system draws pair cleanly."""
    c_mod = _load_script("scripts/certify_v6_release.py", "certify_v6_test_rt61")

    # (2) Missing raw UTMOS/WER/tile MUST fail closed (never pass silently!)
    v5_minimal = [{"uid": f"u{i:02d}", "heldout_score": 0.0} for i in range(25)]
    cand_minimal = [{"uid": f"u{i:02d}", "heldout_score": 0.0} for i in range(25)]
    res_miss = c_mod.check_heldout_non_regression(0.0, [0.0, 0.0], 0.0, [0.0, 0.0], cand_heldout_clips=cand_minimal, v5_heldout_clips=v5_minimal)
    assert res_miss["pass"] is False
    assert res_miss["reason"].startswith("rt58a_raw_inputs_missing:")
    assert set(res_miss["raw_heldout_non_regression"]["missing_metrics"]) == {"utmos", "wer", "tile"}

    # (3) Pooled WER Σedits/Σref vs naive mean-of-ratios:
    # Construct 30 clips where cand has 0 edits on 25-word clips and 1 edit on 5-word clips,
    # while v5 has 2 edits on 25-word clips and 0 edits on 5-word clips.
    # Pooled corpus WER: cand = 15/(15*5+15*25)=3.33% < v5 = 30/450=6.67% (cand improves!),
    # whereas naive mean-of-clip-WER would say cand = 10% > v5 = 4% (wrong!).
    v5_wer = []
    cand_wer = []
    for i in range(30):
        if i % 2 == 0:
            v5_wer.append({"uid": f"w{i:02d}", "heldout_score": 0.0, "utmos": 4.45, "wer_edits": 0, "wer_ref_words": 5, "tile_pct": 25.0})
            cand_wer.append({"uid": f"w{i:02d}", "heldout_score": 0.0, "utmos": 4.45, "wer_edits": 1, "wer_ref_words": 5, "tile_pct": 25.0})
        else:
            v5_wer.append({"uid": f"w{i:02d}", "heldout_score": 0.0, "utmos": 4.45, "wer_edits": 2, "wer_ref_words": 25, "tile_pct": 25.0})
            cand_wer.append({"uid": f"w{i:02d}", "heldout_score": 0.0, "utmos": 4.45, "wer_edits": 0, "wer_ref_words": 25, "tile_pct": 25.0})
    raw_wer = c_mod.check_raw_heldout_non_regression(cand_wer, v5_wer, n_boot=200, seed=20260601)
    assert raw_wer["pass"] is True
    assert raw_wer["metrics"]["wer"]["point_delta"] < 0.0  # -3.333% pooled improvement!

    # (4) Exact system-level paired bootstrap draws from xsr.v6_clips/v1 receipts
    uids = [f"c{i:03d}" for i in range(25)]
    sha = "a" * 64
    draws_v5 = {
        "schema": "xsr.v6_clips/v1",
        "uids": uids,
        "uid_list_sha256": sha,
        "paired_bootstrap_draws": {
            "seed": 20260601,
            "n_boot": 50,
            "n_clips": 25,
            "uid_list_sha256": sha,
            "composite_draws": [0.30 + 0.001 * i for i in range(50)],
            "heldout_draws": [0.0] * 50,
            "utmos_draws": [4.45 + 0.001 * i for i in range(50)],
            "wer_pooled_draws": [2.0 + 0.01 * i for i in range(50)],
            "tile_max_hop_draws": [28.0 + 0.02 * i for i in range(50)],
        },
    }
    draws_cand_tile_reg = {
        "schema": "xsr.v6_clips/v1",
        "uids": uids,
        "uid_list_sha256": sha,
        "paired_bootstrap_draws": {
            "seed": 20260601,
            "n_boot": 50,
            "n_clips": 25,
            "uid_list_sha256": sha,
            "composite_draws": [0.22 + 0.001 * i for i in range(50)],
            "heldout_draws": [0.0] * 50,
            "utmos_draws": [4.46 + 0.001 * i for i in range(50)],
            "wer_pooled_draws": [1.8 + 0.01 * i for i in range(50)],
            "tile_max_hop_draws": [31.5 + 0.02 * i for i in range(50)],  # +3.5pp tile regression despite heldout==0!
        },
    }
    comp_d = c_mod.compute_paired_bootstrap_delta_ci(draws_cand_tile_reg, draws_v5, score_key="composite_score")
    assert comp_d["method"] == "paired_system_bootstrap_draws" and comp_d["strictly_negative"] is True
    raw_sys = c_mod.check_raw_heldout_non_regression(draws_cand_tile_reg, draws_v5)
    assert raw_sys["pass"] is False
    assert raw_sys["metrics"]["tile"]["method"] == "paired_system_bootstrap_draws"
    assert raw_sys["metrics"]["tile"]["pass"] is False

    # Mismatched uid_list_sha256 must fail closed
    draws_bad_sha = {**draws_cand_tile_reg, "uid_list_sha256": "b" * 64, "paired_bootstrap_draws": {**draws_cand_tile_reg["paired_bootstrap_draws"], "uid_list_sha256": "b" * 64}}
    with pytest.raises(ValueError, match="uid_list_sha256 mismatch"):
        c_mod.compute_paired_bootstrap_delta_ci(draws_bad_sha, draws_v5, score_key="composite_score")


def test_rt64_release_requires_ranked_humans_and_checks_selection_paths(tmp_path: Path):
    """RT-64(a)/(b) + checkable selection_integrity: release certifier and XSR_PAPER_FINAL=1 refuse pending Jenny, and Phase-1 dev_clean100 paths fail closed."""
    bin_path = Path("/bin/true")
    if not bin_path.is_file():
        pytest.skip("/bin/true unavailable on platform")

    # (a) Certifier with --require-ranked-humans fails closed on a directory where real_human_jenny_l0_48k is pending
    eng_dir = tmp_path / "engines_pending_jenny"
    eng_dir.mkdir()
    src_engines = REPO_ROOT / "benchmarks" / "v6" / "engines"
    for p in sorted(src_engines.glob("*.json")):
        if p.name.endswith(".clips.json"):
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        if p.name == "real_human_jenny_l0_48k.json":
            data["provenance"]["scoring_mode"] = "v5_migrated_pending_wav_rescore"
            data["v6_super_loss"]["composite_score"] = None
            data["v6_super_loss"]["heldout_composite_score"] = None
            data["v6_super_loss"]["term_breakdown"] = None
            data["v6_super_loss"]["composite_ci95"] = None
            data["v6_super_loss"]["heldout_ci95"] = None
        (eng_dir / p.name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    def _mk_rec(folder: Path, prefix: str, eid: str, sl: float, ci: list[float]):
        folder.mkdir(parents=True, exist_ok=True)
        v3_p = folder / f"{prefix}_v3.json"
        v3_p.write_text(json.dumps({
            "schema_version": "xsr.tts_benchmark_entry/v6",
            "engine_id": eid,
            "eval_split": "model_select",
            "v6_super_loss": {
                "formula_version": "xsr.hpl_v6_superloss/v3",
                "formula_version_sha256": "b" * 64,
                "composite_score": sl,
                "composite_ci95": ci,
                "heldout_composite_score": round(sl * 0.8, 4),
                "heldout_ci95": [round(ci[0] * 0.8, 4), round(ci[1] * 0.8, 4)],
                "term_breakdown": {"term_tile": 0.01},
            },
            "anti_goodhart_sentinel": {
                "excluded_from_training_target": True,
                "sentinel_version": "sentinel_common_v6",
                "frozen_sentinel_p_human": 0.35,
                "sentinel_eval_protocol": "strict_unseen_full_ensemble",
                "sentinel_out_of_sample": True,
            },
            "economics": {"energy_mj_per_audio_sec": 55.0},
        }), encoding="utf-8")
        g_p = folder / f"{prefix}_gate.json"
        g_p.write_text(json.dumps({"schema": "xsr.hsi/v6", "pass": True, "eval_split": "model_select", "gates": []}), encoding="utf-8")
        return v3_p, g_p

    a_v3, a_gate = _mk_rec(tmp_path / "ms", "a", "xsr_v6_0_0_trackA_int8", 0.21, [0.19, 0.23])
    b_v3, b_gate = _mk_rec(tmp_path / "ms", "b", "xsr_v6_0_0_int8", 0.18, [0.16, 0.20])
    v5_v3, _ = _mk_rec(tmp_path / "ms", "v5", "xsr_v5_0_0_int8", 0.35, [0.33, 0.37])
    ph = "9" * 64
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "python" / "xsr")}

    out_rt64 = tmp_path / "out_rt64"
    p_rt64 = subprocess.run([
        sys.executable, str(REPO_ROOT / "scripts" / "certify_v6_release.py"),
        "--xsr-bin", str(bin_path), "--out-dir", str(out_rt64),
        "--skip-live-binary-checks", "--require-ranked-humans",
        "--benchmarks-engines-dir", str(eng_dir),
        "--track-a-v3-receipt", str(a_v3), "--track-a-gate-receipt", str(a_gate),
        "--track-a-avx2-sha256", ph, "--track-a-neon-sha256", ph,
        "--track-b-v3-receipt", str(b_v3), "--track-b-gate-receipt", str(b_gate),
        "--track-b-avx2-sha256", ph, "--track-b-neon-sha256", ph,
        "--v5-model-select-v3-receipt", str(v5_v3), "--allow-unpaired-smoke",
    ], env=env, capture_output=True, text=True)
    assert p_rt64.returncode == 1
    sel_rt64 = json.loads((out_rt64 / "selection_decision.json").read_text(encoding="utf-8"))
    assert sel_rt64["decision"]["ship_ready"] is False
    assert sel_rt64["decision"]["stage"] == "rt64_unranked_human_fail_closed"
    assert sel_rt64["rt64_ranked_humans_check"]["pass"] is False

    # (b) Checkable selection_integrity: feeding a dev_clean100 path into Phase-1 Track B fails closed!
    bad_b_v3, bad_b_gate = _mk_rec(tmp_path / "dev_clean100_cased", "b", "xsr_v6_0_0_int8", 0.18, [0.16, 0.20])
    out_leak = tmp_path / "out_leak"
    p_leak = subprocess.run([
        sys.executable, str(REPO_ROOT / "scripts" / "certify_v6_release.py"),
        "--xsr-bin", str(bin_path), "--out-dir", str(out_leak),
        "--skip-live-binary-checks",
        "--track-a-v3-receipt", str(a_v3), "--track-a-gate-receipt", str(a_gate),
        "--track-a-avx2-sha256", ph, "--track-a-neon-sha256", ph,
        "--track-b-v3-receipt", str(bad_b_v3), "--track-b-gate-receipt", str(bad_b_gate),
        "--track-b-avx2-sha256", ph, "--track-b-neon-sha256", ph,
        "--v5-model-select-v3-receipt", str(v5_v3), "--allow-unpaired-smoke",
    ], env=env, capture_output=True, text=True)
    assert p_leak.returncode == 1
    sel_leak = json.loads((out_leak / "selection_decision.json").read_text(encoding="utf-8"))
    assert sel_leak["decision"]["ship_ready"] is False
    assert sel_leak["decision"]["stage"] == "rt52_selection_leakage_fail_closed"
    assert sel_leak["selection_integrity"]["dev_clean100_and_test_153_consulted"] is True
    assert sel_leak["selection_integrity"]["leakage_violations"]

    # (c) RT-64(b): docs/paper/build.sh enforces --strict --require-ranked-humans under XSR_PAPER_FINAL=1
    build_sh = (REPO_ROOT / "docs" / "paper" / "build.sh").read_text(encoding="utf-8")
    assert "--strict --require-ranked-humans" in build_sh
    v_fail = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "v6" / "validate_benchmarks.py"), "--engines-dir", str(eng_dir), "--strict", "--require-ranked-humans", "--check"],
        capture_output=True,
        text=True,
    )
    assert v_fail.returncode != 0, "validate_benchmarks --strict --require-ranked-humans must fail while Jenny is pending"


def test_rt67_pause_gate_fail_closed_in_trainer_and_certifier():
    """RT-67: p15_ms=None with n_pauses==0 fails closed (p15_ok=False, reason='no_pauses'), None w/o count is 'undefined' (HOLD), and certifier refuses p15_ok != True."""
    tr_mod = _load_script("scripts/train_v6_acoustic_e2e_48k.py", "train_v6_e2e_rt67_test")
    c_mod = _load_script("scripts/certify_v6_release.py", "certify_v6_rt67_test")

    g_zero = tr_mod.gate_decision(
        anchor_l1=0.65, anchor_base=0.70, p15_ms=None, p15_base=None, p15_n_pauses=0,
        ctc=3.0, ctc_base=3.5, anchor_tol=0.10, p15_target_ms=150.0, p15_tol=0.20, ctc_tol=0.15, ctc_abs_max=6.0,
    )
    assert g_zero["p15_ok"] is False
    assert g_zero["p15_reason"] == "no_pauses"
    assert g_zero["anchor_ok"] is False

    g_undef = tr_mod.gate_decision(
        anchor_l1=0.65, anchor_base=0.70, p15_ms=None, p15_base=None, p15_n_pauses=None,
        ctc=3.0, ctc_base=3.5, anchor_tol=0.10, p15_target_ms=150.0, p15_tol=0.20, ctc_tol=0.15, ctc_abs_max=6.0,
    )
    assert g_undef["p15_ok"] == "undefined"
    assert g_undef["anchor_ok"] is False

    g_pass = tr_mod.gate_decision(
        anchor_l1=0.65, anchor_base=0.70, p15_ms=180.0, p15_base=170.0, p15_n_pauses=21,
        ctc=3.0, ctc_base=3.5, anchor_tol=0.10, p15_target_ms=150.0, p15_tol=0.20, ctc_tol=0.15, ctc_abs_max=6.0,
    )
    assert g_pass["p15_ok"] is True
    assert g_pass["anchor_ok"] is True

    # Certifier refuses any sentinel receipt whose last gate record has p15_ok != True
    assert c_mod.check_sentinel_p15_gate({"gates": {"p15_ok": None}})["pass"] is False
    assert c_mod.check_sentinel_p15_gate({"gates": {"p15_ok": False}})["pass"] is False
    assert c_mod.check_sentinel_p15_gate({"gates": {"p15_ok": "undefined"}})["pass"] is False
    assert c_mod.check_sentinel_p15_gate({"gates": {"p15_ok": True}, "freerun_15x_n_pauses": 21})["pass"] is True
