from __future__ import annotations

import dataclasses
import json
import os
import py_compile
import tempfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from xsr.export import SCHEMA_V5, SCHEMA_V6, export_bundle
from xsr.g2p import B_COMMA_ID, B_PARAGRAPH_ID, BREATH_ID, BREATH_SOFT_ID, SIL_ID, SP_LONG_ID
from xsr.models.acoustic import (
    ACOUSTIC_PRESETS,
    XsrAcousticModel,
    estimate_acoustic_macs_per_sec,
    warmstart_acoustic_v6_from_v5,
)
from xsr.models.vocos import (
    VOCOS_PRESETS,
    SynthesisTrainingResult,
    XsrVocos,
    estimate_vocos_macs_per_sec,
    warmstart_vocos_v6_from_v5,
)
from xsr.qat import apply_int8_qat, int8_qat_targets

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def _make_vocos_inputs(B: int = 2, T: int = 24, n_mels: int = 128):
    torch.manual_seed(42)
    mel = torch.randn(B, T, n_mels)
    pros = torch.randn(B, T, 3)
    pros[..., 1] = torch.linspace(0.0, 1.0, T).unsqueeze(0).expand(B, T)
    ap = torch.rand(B, T, 4) * 0.5
    f0 = torch.full((B, T), 210.0)
    vuv = (torch.arange(T).unsqueeze(0).expand(B, T) >= 4).float()
    return mel, pros, ap, f0, vuv


def test_synthesis_training_result_immutability_and_two_draw_isolation():
    torch.manual_seed(7)
    voc = XsrVocos(VOCOS_PRESETS["NSF_VOCOS_48K_V6"]).train()
    mel, pros, ap, f0, vuv = _make_vocos_inputs(B=2, T=20)

    # First verify legacy call sets _last_v3_aux/_last_anchor
    wav_legacy, bal_legacy = voc(mel, return_balancer=True, prosody=pros, ap_4band=ap, f0_hz=f0, vuv=vuv, seed=11)
    assert wav_legacy.shape == (2, (20 - 1) * 480 + 1920)
    assert torch.isfinite(bal_legacy)
    sentinel_aux = voc._last_v3_aux
    sentinel_anchor = voc._last_anchor
    assert sentinel_aux is not None and sentinel_anchor is not None

    # Now perform two independent seeded draws via return_result=True
    res1 = voc(
        mel, return_balancer=True, prosody=pros, ap_4band=ap, f0_hz=f0, vuv=vuv,
        seed=101, return_result=True, route_id="route_d_draw1",
    )
    res2 = voc(
        mel, prosody=pros, ap_4band=ap, f0_hz=f0, vuv=vuv,
        seed=202, return_result=True, route_id="route_d_draw2",
    )
    assert isinstance(res1, SynthesisTrainingResult)
    assert isinstance(res2, SynthesisTrainingResult)
    assert res1.route_id == "route_d_draw1" and res1.seed == 101
    assert res2.route_id == "route_d_draw2" and res2.seed == 202
    assert res1.balancer is not None and res2.balancer is None

    # Frozen dataclass immutability
    with pytest.raises(dataclasses.FrozenInstanceError):
        res1.route_id = "mutated"  # type: ignore[misc]

    # Strict isolation: draw 2 never overwrites draw 1 OR legacy mutable slots!
    assert res1.source_aux is not None and res2.source_aux is not None
    assert res1.source_aux is not res2.source_aux
    assert voc._last_v3_aux is sentinel_aux
    assert voc._last_anchor is sentinel_anchor
    assert not torch.allclose(res1.waveform, res2.waveform)
    assert not torch.allclose(res1.source_aux["noise_re"], res2.source_aux["noise_re"])


def test_vocos_v6_architecture_grads_lookahead_and_smooth_erb128():
    torch.manual_seed(13)
    cfg = VOCOS_PRESETS["NSF_VOCOS_48K_V6"]
    assert cfg.d_model == 320 and cfg.ffn_mult == 3 and cfg.n_blocks == 8
    assert cfg.n_erb_noise == 128 and cfg.lookahead_blocks == 2 and cfg.exc_stride == 4
    voc = XsrVocos(cfg).train()
    assert voc.exc_in is not None and voc.exc_in.in_features == 120
    assert voc.exc_mid is not None and voc.exc_mid.in_features == 120
    assert voc.source_ctrl_head.out_features == 10
    assert voc.head.out_features == 2 * 427 + 128

    # Smooth 128-ERB partition of unity (every FFT bin column sums to 1.0)
    col_sum = voc.erb_to_bin.sum(dim=0)
    assert torch.allclose(col_sum, torch.ones_like(col_sum), atol=1e-5)

    # Forward + backward checking live gradients into ALL 10 source_ctrl_head channels (including [6..9]!)
    mel, pros, ap, f0, vuv = _make_vocos_inputs(B=1, T=16)
    res = voc(mel, return_balancer=True, prosody=pros, ap_4band=ap, f0_hz=f0, vuv=vuv, seed=777, return_result=True)
    assert res.waveform.shape == (1, (16 - 1) * 480 + 1920)
    assert torch.isfinite(res.waveform).all()
    assert res.source_aux is not None
    for key in ("sigma_jit", "sigma_shim", "hf_gate_depth", "hf_gate_phase"):
        assert key in res.source_aux

    loss = res.waveform.square().mean() + 0.01 * res.balancer
    loss.backward()
    sc_bias_grad = voc.source_ctrl_head.bias.grad
    assert sc_bias_grad is not None and torch.isfinite(sc_bias_grad).all()
    # Channels 6 (sigma_jit), 7 (sigma_shim), 8 (hf_gate_depth), 9 (hf_gate_phase) MUST receive nonzero grads!
    assert sc_bias_grad[6].abs().item() > 0.0, "sigma_jit channel [6] got zero gradient!"
    assert sc_bias_grad[7].abs().item() > 0.0, "sigma_shim channel [7] got zero gradient!"
    assert sc_bias_grad[8].abs().item() > 0.0, "hf_gate_depth channel [8] got zero gradient!"
    assert sc_bias_grad[9].abs().item() > 0.0, "hf_gate_phase channel [9] got zero gradient!"

    # Verify exact 2-frame lookahead budget (0 ms extra TTFA): perturbing frames >= 18 must NOT affect anchor[:16]
    voc.eval()
    mel1, pros1, ap1, f01, vuv1 = _make_vocos_inputs(B=1, T=24)
    mel2 = mel1.clone()
    mel2[:, 18:, :] += 4.0
    with torch.no_grad():
        r1 = voc(mel1, prosody=pros1, ap_4band=ap1, f0_hz=f01, vuv=vuv1, seed=99, return_result=True)
        r2 = voc(mel2, prosody=pros1, ap_4band=ap1, f0_hz=f01, vuv=vuv1, seed=99, return_result=True)
    assert r1.anchor is not None and r2.anchor is not None
    diff = (r1.anchor[:, :16, :] - r2.anchor[:, :16, :]).abs().max().item()
    assert diff < 1e-5, f"Lookahead exceeded 2-frame budget! max diff={diff}"


def test_acoustic_v6_forward_backward_elastic_15x_and_breath_timbre():
    torch.manual_seed(21)
    cfg = ACOUSTIC_PRESETS["XSR_V6_48K_STUDIO"]
    assert cfg.decoder.ffn_mult == 3
    assert cfg.flow_dim == 256 and cfg.refiner_lookahead == 1
    assert cfg.learned_rate_elastic and cfg.breath_timbre_dim == 4
    ac = XsrAcousticModel(cfg).train()
    assert ac.rate_pause_exponents is not None and ac.rate_pause_exponents.shape == (6,)
    assert ac.rate_dur_head is not None and ac.breath_timbre_proj is not None
    assert ac.flow_refiner is not None and ac.flow_refiner.blocks[0].pad_r == 1
    assert all(blk.pad_r == 0 for blk in ac.flow_refiner.blocks[1:])

    # Synthetic sequence containing vowels, consonants, comma, sentence pause, paragraph pause, and breath tokens
    phones = torch.tensor(
        [[SIL_ID, 20, 8, 30, B_COMMA_ID, 22, 10, SP_LONG_ID, BREATH_ID, 25, 12, B_PARAGRAPH_ID, BREATH_SOFT_ID, 28, 14, SIL_ID]],
        dtype=torch.long,
    )
    lens = torch.tensor([phones.shape[1]], dtype=torch.long)
    spk = torch.tensor([0], dtype=torch.long)

    # Realistic ~65 ms mean phoneme durations (log1p(6.4) ~= 2.0) so elastic scaling is in active regime
    with torch.no_grad():
        ac.dur_flow.out_proj.bias.fill_(2.0)

    # Closed-loop free-run at 1.5x speed (dur_scale=2/3) -> gradients MUST flow to rate_pause_exponents, rate_dur_head, breath_timbre_proj!
    out_15x = ac.forward_closed_loop(phones, lens, spk, chunk=4, text_chunk=16, max_t100=160, dur_scale=2.0 / 3.0)
    assert torch.isfinite(out_15x["mel_raw"]).all()
    assert "breath_timbre_z" in out_15x
    loss = out_15x["mel_raw"].square().mean() + out_15x["pred_durs"].square().mean()
    loss.backward()
    assert ac.rate_pause_exponents.grad is not None and ac.rate_pause_exponents.grad.abs().sum().item() > 0.0
    assert (ac.rate_pause_exponents.grad.abs() > 0.0).all(), f"Some boundary class got 0 grad: {ac.rate_pause_exponents.grad}"
    assert ac.rate_dur_head.weight.grad is not None and ac.rate_dur_head.weight.grad.abs().sum().item() > 0.0
    assert ac.breath_timbre_proj.weight.grad is not None and ac.breath_timbre_proj.weight.grad.abs().sum().item() > 0.0

    # Verify v6 protects sentence/paragraph pauses at 1.5x strictly better than v5's hardcoded 1.35 exponent!
    ac.eval()
    ac_v5 = XsrAcousticModel(ACOUSTIC_PRESETS["XSR_V5_48K_STUDIO"]).eval()
    d_raw = torch.full((1, phones.shape[1]), 20.0)
    h_dummy = torch.zeros((1, phones.shape[1], cfg.text_enc.d_model))
    valid_m = torch.ones_like(phones, dtype=torch.bool)
    with torch.no_grad():
        d_v5_15x = ac_v5._apply_elastic_dur_scale(d_raw, phones, h_dummy, valid_m, 2.0 / 3.0, -torch.log(torch.tensor(2.0 / 3.0)).item())
        d_v6_15x = ac._apply_elastic_dur_scale(d_raw, phones, h_dummy, valid_m, 2.0 / 3.0, -torch.log(torch.tensor(2.0 / 3.0)).item())
    # Sentence pause (idx 7) & paragraph pause (idx 11) must be significantly longer under v6 than v5,
    # and preserve strict paragraph > sentence > comma hierarchy at 1.5x speed!
    assert d_v6_15x[0, 7].item() > d_v5_15x[0, 7].item() * 1.15
    assert d_v6_15x[0, 11].item() > d_v5_15x[0, 11].item() * 1.20
    assert d_v6_15x[0, 11].item() > d_v6_15x[0, 7].item() > d_v6_15x[0, 4].item()

    # Verify breath_timbre_proj modifies ONLY breath tokens and varies across seeds
    with torch.no_grad():
        h0 = torch.zeros((1, phones.shape[1], cfg.text_enc.d_model))
        txt_pad = torch.zeros_like(phones, dtype=torch.bool)
        hb1, _ = ac._inject_breath_timbre(h0, phones, txt_pad, temp=0.8, seed=100)
        hb2, _ = ac._inject_breath_timbre(h0, phones, txt_pad, temp=0.8, seed=200)
    is_breath = (phones == BREATH_ID) | (phones == BREATH_SOFT_ID)
    assert (hb1[~is_breath]).abs().max().item() == 0.0
    assert (hb1[is_breath] - hb2[is_breath]).abs().max().item() > 1e-4


def test_v5_to_v6_warmstart_transfer_vocos_and_acoustic():
    torch.manual_seed(33)
    # 1. Vocos v5 -> v6 warmstart
    voc_v5 = XsrVocos(VOCOS_PRESETS["NSF_VOCOS_48K_V5"]).eval()
    voc_v6 = XsrVocos(VOCOS_PRESETS["NSF_VOCOS_48K_V6"]).train()
    stats_v = warmstart_vocos_v6_from_v5(voc_v6, voc_v5.state_dict())
    assert stats_v["exact"] >= 1 and stats_v["partial"] >= 15
    assert float(voc_v6.source_ctrl_head.bias[8].item()) == pytest.approx(-3.0, abs=1e-5)

    mel, pros, ap, f0, vuv = _make_vocos_inputs(B=1, T=16)
    res_v6 = voc_v6(mel, prosody=pros, ap_4band=ap, f0_hz=f0, vuv=vuv, seed=55, return_result=True)
    assert torch.isfinite(res_v6.waveform).all()
    # Confirm widened pw2[:, 768:] gets nonzero gradient immediately on step 1!
    res_v6.waveform.square().mean().backward()
    assert voc_v6.blocks[0].pw2.weight.grad[:, 768:].abs().sum().item() > 0.0

    # 2. Acoustic v5 -> v6 warmstart
    ac_v5 = XsrAcousticModel(ACOUSTIC_PRESETS["XSR_V5_48K_STUDIO"]).eval()
    ac_v6 = XsrAcousticModel(ACOUSTIC_PRESETS["XSR_V6_48K_STUDIO"]).train()
    stats_a = warmstart_acoustic_v6_from_v5(ac_v6, ac_v5.state_dict())
    assert stats_a["exact"] > 100
    assert stats_a["pruned_ffn"] == 20  # 10 decoder blocks * 2 FFNs each!
    assert stats_a["widened_flow"] > 10
    assert stats_a["fresh"] >= 3  # rate_pause_exponents, rate_dur_head, breath_timbre_proj

    phones = torch.randint(6, 60, (1, 12))
    lens = torch.tensor([12])
    spk = torch.tensor([0])
    out_a = ac_v6(phones, lens, spk, chunk=4, text_chunk=16)
    assert torch.isfinite(out_a["mel_raw"]).all()


def test_qat_allowlist_matches_rust_1_to_1():
    # Vocoder v5 & v6: source_ctrl_head MUST NOT be quantized!
    for preset in ("NSF_VOCOS_48K_V5", "NSF_VOCOS_48K_V6"):
        voc = XsrVocos(VOCOS_PRESETS[preset])
        targets = set(int8_qat_targets(voc, is_vocos=True, postnet_layers=0))
        for fp32_key in ("head", "exc_in", "exc_mid", "source_ctrl_head"):
            assert fp32_key not in targets, f"{preset}: {fp32_key} leaked into INT8 QAT!"
        assert "in_conv" in targets
        assert "blocks.0.pw1" in targets and "blocks.7.pw2" in targets
        applied = apply_int8_qat(voc, is_vocos=True, postnet_layers=0)
        assert set(applied) == targets

    # Acoustic v5 & v6: rate_txt_proj, rate_dec_proj, rate_dur_head, breath_timbre_proj MUST NOT be quantized!
    for preset in ("XSR_V5_48K_STUDIO", "XSR_V6_48K_STUDIO"):
        ac = XsrAcousticModel(ACOUSTIC_PRESETS[preset])
        targets = set(int8_qat_targets(ac, is_vocos=False, postnet_layers=0))
        for fp32_key in (
            "rate_txt_proj", "rate_dec_proj", "rate_dur_head", "breath_timbre_proj",
            "prosody_proj", "up_stem.mel_proj", "flow_refiner.out_proj",
        ):
            assert fp32_key not in targets, f"{preset}: {fp32_key} leaked into INT8 QAT!"
        assert not any(t.startswith(("bidir_clause_enc.", "clause_plan_flow.", "dur_flow.", "prosody_flow.")) for t in targets)
        assert not any(t.endswith((".film", ".spk_film")) for t in targets)
        assert "decoder.blocks.0.ff1.w1" in targets
        assert "flow_refiner.blocks.0.pw1" in targets


def test_export_v6_bundle_and_v5_intactness():
    catalog = {"default": "jenny", "voices": [{"id": "jenny", "name": "Jenny Studio", "speaker": 0}]}

    # 1. v6 bundle export
    ac_v6 = XsrAcousticModel(ACOUSTIC_PRESETS["XSR_V6_48K_STUDIO"]).eval()
    voc_v6 = XsrVocos(VOCOS_PRESETS["NSF_VOCOS_48K_V6"]).eval()
    with tempfile.TemporaryDirectory() as td:
        manifest = export_bundle(ac_v6, voc_v6, td, voice_catalog=catalog)
        assert manifest["schema"] == SCHEMA_V6 == "xsr.bundle/v6"
        arch = json.loads((Path(td) / "arch.json").read_text(encoding="utf-8"))
        assert arch["schema"] == "xsr.bundle/v6"
        assert arch["vocos"]["source_true_v6"] is True
        assert arch["vocos"]["lookahead_blocks"] == 2
        assert arch["vocos"]["exc_stride"] == 4
        assert arch["vocos"]["n_erb_noise"] == 128
        assert arch["vocos"]["d_model"] == 320
        assert arch["acoustic"]["decoder"]["ffn_mult"] == 3
        assert arch["acoustic"]["flow_dim"] == 256
        assert arch["acoustic"]["refiner_lookahead"] == 1
        assert arch["acoustic"]["learned_rate_elastic"] is True
        assert arch["acoustic"]["breath_timbre_dim"] == 4
        assert "prosody_whitening" in arch

        ac_sd = load_file(os.path.join(td, "acoustic.fp32.safetensors"))
        voc_sd = load_file(os.path.join(td, "vocos.fp32.safetensors"))
        assert "rate_pause_exponents" in ac_sd
        assert "rate_dur_head.weight" in ac_sd
        assert "breath_timbre_proj.weight" in ac_sd
        assert voc_sd["source_ctrl_head.weight"].shape == (10, 320)
        assert voc_sd["exc_in.weight"].shape == (320, 120)
        assert voc_sd["room_floor_log"].shape == (128,)

    # 2. v5 bundle export stays 100% intact with zero v6 keys
    ac_v5 = XsrAcousticModel(ACOUSTIC_PRESETS["XSR_V5_48K_STUDIO"]).eval()
    voc_v5 = XsrVocos(VOCOS_PRESETS["NSF_VOCOS_48K_V5"]).eval()
    with tempfile.TemporaryDirectory() as td:
        manifest_v5 = export_bundle(ac_v5, voc_v5, td, voice_catalog=catalog)
        assert manifest_v5["schema"] == SCHEMA_V5 == "xsr.bundle/v5"
        arch_v5 = json.loads((Path(td) / "arch.json").read_text(encoding="utf-8"))
        assert arch_v5["schema"] == "xsr.bundle/v5"
        for v6_key in ("source_true_v6", "lookahead_blocks", "exc_stride"):
            assert v6_key not in arch_v5["vocos"]
        for v6_key in ("refiner_lookahead", "learned_rate_elastic", "breath_timbre_dim"):
            assert v6_key not in arch_v5["acoustic"]


def test_v5_vs_v6_param_mac_rebalancing_and_scripts_compile():
    ac_v5_cfg = ACOUSTIC_PRESETS["XSR_V5_48K_STUDIO"]
    ac_v6_cfg = ACOUSTIC_PRESETS["XSR_V6_48K_STUDIO"]
    voc_v5_cfg = VOCOS_PRESETS["NSF_VOCOS_48K_V5"]
    voc_v6_cfg = VOCOS_PRESETS["NSF_VOCOS_48K_V6"]

    ac_v5_p = XsrAcousticModel(ac_v5_cfg).num_params()
    ac_v6_p = XsrAcousticModel(ac_v6_cfg).num_params()
    voc_v5_p = XsrVocos(voc_v5_cfg).num_params()
    voc_v6_p = XsrVocos(voc_v6_cfg).num_params()

    ac_v5_m = estimate_acoustic_macs_per_sec(ac_v5_cfg)
    ac_v6_m = estimate_acoustic_macs_per_sec(ac_v6_cfg)
    voc_v5_m = estimate_vocos_macs_per_sec(voc_v5_cfg)
    voc_v6_m = estimate_vocos_macs_per_sec(voc_v6_cfg)

    # Rebalanced decoder saves >100M MACs/s while upgrading FlowMelRefiner d_flow 192->256
    assert ac_v5_m["decoder_macs_m"] - ac_v6_m["decoder_macs_m"] > 100.0
    assert ac_v6_m["flow_refiner_macs_m"] > ac_v5_m["flow_refiner_macs_m"]
    # Strided exc_in/exc_mid (480->120) cuts FP32 exc MACs by >3x!
    assert voc_v6_m["exc_macs_m"] < voc_v5_m["exc_macs_m"] * 0.35
    # Total parameter budget stays compact (v6 acoustic is smaller than v5!)
    assert ac_v6_p < ac_v5_p
    assert voc_v6_p > voc_v5_p

    # All 3 v6 scripts must syntax-compile cleanly
    for rel in (
        "scripts/train_v6_vocoder_48k.py",
        "scripts/train_v6_acoustic_e2e_48k.py",
        "scripts/eval_v6_gate.py",
    ):
        py_compile.compile(str(REPO_ROOT / rel), doraise=True)


def test_rt2_warmstart_extracts_vocoder_subdict_and_covers_90pct():
    """RT-2 regression test: combined archive with acoustic `ema` + `vocoder_ema` MUST extract vocoder."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "train_v6_vocoder_48k_mod", str(REPO_ROOT / "scripts/train_v6_vocoder_48k.py")
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    ac_v5 = XsrAcousticModel(ACOUSTIC_PRESETS["XSR_V5_48K_STUDIO"])
    voc_v5 = XsrVocos(VOCOS_PRESETS["NSF_VOCOS_48K_V5"])
    voc_v6 = XsrVocos(VOCOS_PRESETS["NSF_VOCOS_48K_V6"])

    combined_archive = {
        "model": ac_v5.state_dict(),
        "ema": ac_v5.state_dict(),
        "vocoder": voc_v5.state_dict(),
        "vocoder_ema": voc_v5.state_dict(),
    }
    extracted = mod._extract_state_dict(combined_archive)
    assert "head.weight" in extracted and "blocks.0.pw1.weight" in extracted
    assert len(extracted) == len(voc_v5.state_dict())

    ws_stats = warmstart_vocos_v6_from_v5(voc_v6, extracted)
    covered = int(ws_stats["exact"]) + int(ws_stats["partial"])
    assert covered >= int(0.90 * len(extracted)), f"Expected >=90% coverage, got {covered}/{len(extracted)}: {ws_stats}"

    # Verify v5-arch load also gets 100% match from the extracted dict
    voc_v5_target = XsrVocos(VOCOS_PRESETS["NSF_VOCOS_48K_V5"])
    miss, unexp = voc_v5_target.load_state_dict(extracted, strict=False)
    assert len(miss) == 0 and len(unexp) == 0


def test_rt12_splits_fail_closed_and_leakage_guard(tmp_path):
    """RT-12 regression test: fail-closed splits_v6.json hash/disjointness & dataloader filtering."""
    import hashlib
    import importlib.util

    from xsr.hvo6.splits import (
        assert_train_eval_disjoint,
        compute_manifest_sha256,
        load_and_verify_splits,
    )

    def _sha_list(items):
        h = hashlib.sha256()
        for s in items:
            h.update((s + "\n").encode("utf-8"))
        return h.hexdigest()

    splits = {
        "train": ["jenny_00001", "jenny_00002", "jenny_00003"],
        "controller_dev": ["jenny_18000"],
        "model_select": ["jenny_18001"],
        "locked_test": ["jenny_18500"],
    }
    payload = {
        "schema": "xsr.splits/v6",
        "splits": splits,
        "split_sha256": {k: _sha_list(v) for k, v in splits.items()},
        "excluded_cross_split_text_duplicates": [{"uid": "jenny_00099", "original_target": "train"}],
    }
    payload["manifest_sha256"] = compute_manifest_sha256(payload)
    sp_path = tmp_path / "splits_v6.json"
    sp_path.write_text(json.dumps(payload), encoding="utf-8")

    # 1. Valid manifest passes + pinned sha matches
    loaded = load_and_verify_splits(sp_path, expected_sha256=payload["manifest_sha256"])
    assert loaded["manifest_sha256"] == payload["manifest_sha256"]

    # 2. Missing file fails closed
    with pytest.raises(FileNotFoundError):
        load_and_verify_splits(tmp_path / "does_not_exist.json")

    # 3. Wrong pinned sha fails closed
    with pytest.raises(ValueError, match="--splits-sha256 mismatch"):
        load_and_verify_splits(sp_path, expected_sha256="0" * 64)

    # 4. Tampered manifest fails closed
    bad = dict(payload)
    bad["splits"] = dict(splits, train=["jenny_00001", "jenny_00002", "jenny_00003", "jenny_18500"])
    bad_path = tmp_path / "bad_splits.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest_sha256 mismatch"):
        load_and_verify_splits(bad_path)

    # 5. Re-signed overlapping manifest still fails closed on disjointness
    bad["split_sha256"] = {k: _sha_list(v) for k, v in bad["splits"].items()}
    bad["manifest_sha256"] = compute_manifest_sha256(bad)
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty UID overlap"):
        load_and_verify_splits(bad_path)

    # 6. Runtime dataloader disjointness guard catches every forbidden class
    assert_train_eval_disjoint(["jenny_00001", "jenny_00002"], loaded)
    for leaky in ("jenny_18000", "jenny_18001", "jenny_18500", "jenny_00099", "jenny_77777"):
        with pytest.raises(AssertionError, match="RT-12 leakage guard FAILED"):
            assert_train_eval_disjoint(["jenny_00001", leaky], loaded)

    # 7. JennyVocoderDatasetV6 strictly filters to allowed_uids
    spec = importlib.util.spec_from_file_location(
        "train_v6_vocoder_48k_rt12", str(REPO_ROOT / "scripts/train_v6_vocoder_48k.py")
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    mf = tmp_path / "manifest_train.jsonl"
    rows = [
        {"uid": "jenny_00001", "split": "train", "n_frames": 200},
        {"uid": "jenny_18000", "split": "train", "n_frames": 200},
        {"uid": "jenny_18500", "split": "train", "n_frames": 200},
        {"uid": "jenny_00099", "split": "train", "n_frames": 200},
    ]
    mf.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    wh = {"log_f0_mean": 5.0, "log_f0_std": 0.2, "log_e_mean": -2.0, "log_e_std": 1.0}
    ds = mod.JennyVocoderDatasetV6(
        str(mf), tmp_path, wh, crop_frames=128, preload_ram=False,
        allowed_uids=set(loaded["splits"]["train"]),
    )
    assert [r["uid"] for r in ds.rows] == ["jenny_00001"]
    assert_train_eval_disjoint([r["uid"] for r in ds.rows], loaded)

    # 8. If real splits_v6.json exists on this host, verify it end-to-end including v5-unseen dev range
    real_splits = Path("/mnt/xbabe3-external/xsr/v6_studio/refbank/splits_v6.json")
    if real_splits.is_file():
        real = load_and_verify_splits(real_splits)
        assert real["verification"]["controller_dev_and_model_select_v5_unseen"] is True
        for split_name in ("controller_dev", "model_select"):
            for u in real["splits"][split_name]:
                sid = int(u.split("_")[-1])
                assert 18000 <= sid < 18250, f"{split_name} leaked v5-seen seq_id {sid}"
        assert_train_eval_disjoint(real["splits"]["train"], real)


def test_rt33_sentinel_partition_zero_grad_and_rt35_nan_disable():
    """RT-33 & RT-35 regression test: 70/30 active/sentinel zero-grad enforcement + NaN auto-disable."""
    from xsr.hvo6 import (
        NOMINAL_FAMILY_SHARES,
        SENTINEL_PARTITION_V6,
        AntiGoodhartSentinelAuditor,
        FullParameterBudgetController,
        Hvo6WaveformFamilySuite,
        sentinel_partition_sha256,
    )

    # 1. Partition disjointness & deterministic SHA-256
    sha1 = sentinel_partition_sha256()
    sha2 = sentinel_partition_sha256()
    assert sha1 == sha2 and len(sha1) == 64
    for fam, spec in SENTINEL_PARTITION_V6.items():
        act, sen = set(spec["active"]), set(spec["sentinel"])
        assert len(act) >= 1 and len(sen) >= 1
        assert act.isdisjoint(sen), f"RT-33 overlap in {fam}: {act & sen}"

    # 2. Enforce exact zero weights on EVERY frozen sentinel sub-term in Hvo6WaveformFamilySuite
    suite = Hvo6WaveformFamilySuite(sr=48_000, enforce_sentinel_split=True, max_consec_nonfinite=3)
    assert suite.f1_source.w["cpp"] == 0.0 and suite.f1_source.w["kurtosis"] == 0.0
    assert suite.f1_source.w["lpc_flatness"] > 0.0 and suite.f1_source.w["lpc_phase_var"] > 0.0 and suite.f1_source.w["glottal_asym"] > 0.0
    assert suite.f1_source.cycle_w1_blend == pytest.approx(0.70, abs=1e-6)
    assert {"profile/diffuse", "air/air_slope_db_oct", "air/scint"}.issubset(suite.f2_fric.exclude_terms)
    assert suite.f3_events.w[2] == 0.0 and suite.f3_events.w[3] > 0.0
    assert suite.f4_tract.w["delta2"] == 0.0 and suite.f4_tract.w["subglottal"] == 0.0
    assert suite.f5_coupling.w_pct == 0.0 and suite.f5_coupling.tremor_beta == 0.0
    assert suite.f6_phase.w_freq == 0.0
    assert suite.f7_breath.w[2] == 0.0
    assert suite.f8_clock.w_prominence == 0.0 and suite.f8_clock.w_curvature == 0.0

    # 3. Direct gradient check: active suite + voiced complex STFT + ReferenceBankV6 length-leakage + 10-domain suite
    torch.manual_seed(7)
    x = (torch.randn(2, 16384) * 0.1).requires_grad_(True)
    y = torch.randn(2, 16384) * 0.1
    fams, diag = suite(x, y, speed=1.5)
    assert len(fams) == 8 and diag["nonfinite_drops_total"] == 0.0

    from xsr.hvo6 import (
        MaskedCyclicClockExcessLoss,
        ProductionCouplingLoss,
        ReferenceBankV6,
        SpeedInvarianceRateLoss,
        voiced_compressed_complex_stft_loss,
    )
    l_cplx = voiced_compressed_complex_stft_loss(x, y, vuv=torch.ones(2, 34))
    assert torch.isfinite(l_cplx) and float(l_cplx.item()) > 0.0
    l_cplx_sil = voiced_compressed_complex_stft_loss(x, y, vuv=torch.zeros(2, 34))
    assert float(l_cplx_sil.item()) == 0.0

    l_rate, _ = SpeedInvarianceRateLoss()(x, y.detach(), speed=1.5)
    assert torch.isfinite(l_rate)

    # Length-leakage reliability penalty in ReferenceBankV6
    import numpy as _np
    rng = _np.random.default_rng(42)
    durs = _np.linspace(1.0, 10.0, 40)
    X_ref = _np.column_stack([durs + rng.normal(0, 0.05, 40), rng.normal(0, 1.0, 40)])
    bank_len = ReferenceBankV6.fit(
        X_ref, ["f_leaky", "f_clean"], ["F1", "F1"], session_ids=[f"s{i % 4}" for i in range(40)], durations_s=durs,
    )
    assert bank_len.reliability[0] < 0.10 and bank_len.reliability[1] > bank_len.reliability[0]

    # Verify 10-domain v5.0.0-complex coverage in eval_v6_gate.py
    import importlib.util
    g_spec = importlib.util.spec_from_file_location("eval_v6_gate_check", str(REPO_ROOT / "scripts/eval_v6_gate.py"))
    g_mod = importlib.util.module_from_spec(g_spec)
    assert g_spec.loader is not None
    g_spec.loader.exec_module(g_mod)
    dom_ids = [cid for cid, _ in g_mod.V5_COMPLEX_SUITE]
    for prefix in ("01-narrative", "02-frication", "03-plosives", "04-prosody", "05-semiotics",
                   "06-technical", "07-heteronyms", "08-oov", "09-punctuation", "10-continuity"):
        assert prefix in dom_ids, f"Missing v5.0.0-complex domain {prefix}"

    # Perturb ONLY sentinel-masked F5/F6/F8 weights to verify they contribute zero gradient under active suite:
    pc_zero_active = ProductionCouplingLoss(w_lagged=0.0, w_pct=0.0)
    l_z, d_z = pc_zero_active(x, y)
    assert "pct" in d_z and float(d_z["pct"].item()) >= 0.0
    g_z = torch.autograd.grad(l_z, x, allow_unused=True)[0]
    assert g_z is None or float(g_z.abs().max().item()) == 0.0

    clk_zero_active = MaskedCyclicClockExcessLoss(hops=(), w_prominence=0.0, w_curvature=0.0)
    l_cz, d_cz = clk_zero_active(x, y)
    assert "prominence" in d_cz and "curvature" in d_cz
    g_cz = torch.autograd.grad(l_cz, x, allow_unused=True)[0]
    assert g_cz is None or float(g_cz.abs().max().item()) == 0.0

    # 4. Sentinel auditor end-to-end refresh produces real active & sentinel metrics
    m0 = suite.evaluate_sentinel_metrics(x.detach(), y)
    assert any(k in m0 for k in SENTINEL_PARTITION_V6["F1"]["sentinel"])
    assert any(k in m0 for k in SENTINEL_PARTITION_V6["F5"]["sentinel"])
    auditor = AntiGoodhartSentinelAuditor(SENTINEL_PARTITION_V6)
    assert auditor.record_refresh(m0, step=0) == {}
    m1 = {k: v * 0.5 for k, v in m0.items()}
    audits = auditor.record_refresh(m1, step=100)
    assert len(audits) >= 4
    assert auditor.family_transfer(audits) is not None

    # 5. RT-35: Non-finite drops are counted and auto-disable family in controller after N consecutive NaNs
    p = torch.nn.Parameter(torch.ones(4))
    ctrl = FullParameterBudgetController([p], shares=dict(NOMINAL_FAMILY_SHARES), rho=0.05)
    orig_run = suite._run_families
    def _fake_nan(*args, **kwargs):
        raw = {f: torch.tensor(1.0) for f in NOMINAL_FAMILY_SHARES}
        raw["F3"] = torch.tensor(float("nan"))
        return raw, {}
    suite._run_families = _fake_nan  # type: ignore[method-assign]
    try:
        for _ in range(3):
            out_f, out_d = suite(x.detach(), y, controller=ctrl)
            assert "F3" not in out_f
            assert "nonfinite_drop/F3" in out_d
        assert suite.nonfinite_drops["F3"] == 3
        assert ctrl.families["F3"].alpha == 0.0 and "rt35_auto_disable" in ctrl.families["F3"].disabled_reason
    finally:
        suite._run_families = orig_run  # type: ignore[method-assign]
