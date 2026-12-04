"""Stage 3A/3B: Profound Closed-Loop End-to-End `XSR ⇄ JSR` Training (`TTS-MWER` + `QAT-INT8`).

Unifies TWO balanced gradient branches per step on `XSR-StreamSync` (CUDA + Apple Silicon MPS):
  1. Anchor Branch (Teacher-Forced + MCR-TTS + Prosody SS + Linear Duration Calibration):
     Preserves frame-level acoustic fidelity, natural speaker timbre, and offline<->streaming parity.
  2. Closed-Loop End-to-End Branch (Free-Running Inference Trajectory):
       Text -> TextEncoder -> DurationPredictor -> Differentiable Soft-LR (STE)
            -> Predicted Prosody -> Multirate Decoder -> UpStem -> PostNet
            -> Frozen Checkpointed VOCOS_M_LA2 -> Differentiable istft_jsr
            -> Anti-Gaming Perturbation (22-32 dB SNR + +-3 dB gain)
            -> Differentiable JSR LogMel -> Frozen JSR D2_S_960h (chunk=0 & chunk=4)
            -> Inverted RNN-T `TTS-MWER` (beam=4 exact expected WER!) + RNN-T NLL + CTC!

Optional `--qat-int8` activates exact per-row centered INT8 Quantization-Aware Training matching
`crates/xsr-kernels` so the final pure-Rust INT8 binary achieves 0.0% PTQ degradation!
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint as grad_ckpt

from xsr.data import AcousticParquetStream
from xsr.features import LogMel
from xsr.jsr_critic import JsrAsrCritic, perturb_waveform_anti_gaming
from xsr.mcr_tts import mcr_tts_losses
from xsr.models.acoustic import ACOUSTIC_PRESETS, XsrAcousticModel
from xsr.models.vocos import VocosConfig, XsrVocos
from xsr.qat import apply_int8_qat
from xsr.train_acoustic import _cosine_lr, _ema_update, _resolve_device

JSR_DATA = os.environ.get("JSR_DATA", "/mnt/xbabe3-external/jsr")
XSR_DATA = os.environ.get("XSR_DATA", "/mnt/xbabe3-external/xsr")


def closed_loop_step(
    model: XsrAcousticModel,
    vocoder: XsrVocos,
    critic: JsrAsrCritic,
    logmel_diff: LogMel,
    batch,
    chunk: int,
    text_chunk: int,
    jsr_chunk: int,
    use_mwer: bool = True,
    mwer_beam: int = 4,
    mwer_tau: float = 1.0,
    cl_max_utts: int = 4,
    cl_max_frames: int = 650,
    anti_gaming_noise: bool = True,
    use_vocoder_roundtrip: bool = True,
) -> dict[str, torch.Tensor]:
    """Run the free-running closed-loop path on up to `cl_max_utts` utterances from `batch`."""
    B = min(batch.phone_ids.shape[0], max(1, int(cl_max_utts)))
    pids = batch.phone_ids[:B]
    plens = batch.phone_lens[:B]
    spks = batch.speaker_ids[:B]
    texts = batch.texts[:B]

    # Bound max length to prevent OOM if a very long duration is predicted early.
    max_t100 = min(int(cl_max_frames), max(120, int(batch.mel_lens[:B].max().item() * 1.35)))
    cl = model.forward_closed_loop(
        phone_ids=pids,
        phone_lens=plens,
        speaker_ids=spks,
        chunk=chunk,
        text_chunk=text_chunk,
        max_t100=max_t100,
        use_ste=True,
    )
    mel_raw = cl["mel_raw"]       # (B, T_cl, 80)
    cl_lens = cl["len_100"]       # (B,)

    if use_vocoder_roundtrip:
        # Gradient-checkpointed frozen XsrVocos -> exact differentiable iSTFT -> anti-gaming noise -> LogMel!
        def _voc_fn(m_in: torch.Tensor) -> torch.Tensor:
            return vocoder(m_in)

        wav_hat = grad_ckpt(_voc_fn, mel_raw.float(), use_reentrant=False)
        if anti_gaming_noise:
            wav_hat = perturb_waveform_anti_gaming(wav_hat)
        mel_for_jsr = logmel_diff(wav_hat)
        jsr_lens = cl_lens.clamp(max=mel_for_jsr.shape[1])
    else:
        mel_for_jsr = mel_raw
        jsr_lens = cl_lens.clamp(max=mel_for_jsr.shape[1])

    jres = critic.closed_loop_losses(
        mel_pred_raw=mel_for_jsr,
        mel_lens=jsr_lens,
        texts=texts,
        mel_real_raw=None,  # Free-running lengths differ from GT; LPIPS is computed on Anchor branch!
        chunk=jsr_chunk,
        use_mwer=use_mwer,
        mwer_beam=mwer_beam,
        mwer_tau=mwer_tau,
        mwer_max_utts=B,
    )
    # Gentle total-duration sanity regularizer so predicted utterance length tracks natural GT length!
    gt_len_f = batch.mel_lens[:B].float().clamp(min=4.0)
    pred_len_f = (
        cl["pred_durs"]
        * (torch.arange(pids.shape[1], device=pids.device)[None] < plens[:, None]).float()
    ).sum(dim=1)
    l_len_ratio = ((pred_len_f - gt_len_f).abs() / gt_len_f).mean()
    jres["l_len_ratio"] = l_len_ratio
    return jres


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", default="XSR_S_MR", choices=list(ACOUSTIC_PRESETS))
    ap.add_argument("--splits", nargs="+", default=["train.clean.100", "train.clean.360", "train.other.500"])
    ap.add_argument("--parquet-root", default=os.path.join(JSR_DATA, "corpora/librispeech/hf_parquet/all"))
    ap.add_argument("--mfa", default=os.path.join(JSR_DATA, "h48-latency/data/mfa_train960_v1/mfa_phones_train960_v1.npz"))
    ap.add_argument("--cache-dir", default=os.path.join(XSR_DATA, "cache/libri960_v1"))
    ap.add_argument("--hard-uids", default="", help="Optional hard_uids.json from xbabe0 miner")
    ap.add_argument("--hard-mix-ratio", type=float, default=0.20)
    ap.add_argument("--init-weights", default="", help="Stage 2B acoustic checkpoint to fine-tune (optional when joining StreamSync hub)")
    ap.add_argument("--vocoder-ckpt", required=True, help="Trained VOCOS_M_LA2 / VOCOS_S checkpoint")
    ap.add_argument("--jsr-critic-ckpt", default=os.path.join(JSR_DATA, "runs/train/D2_S_960h/model-00100000.pt"))
    ap.add_argument("--jsr-ctc-tok", default=os.path.join(JSR_DATA, "tokenizers/librispeech_train_bpe1024.model"))
    ap.add_argument("--jsr-rnnt-tok", default=os.path.join(JSR_DATA, "tokenizers/librispeech_train_bpe4096.model"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--batch-seconds", type=float, default=200.0)
    ap.add_argument("--max-batch-size", type=int, default=32)
    ap.add_argument("--cl-max-utts", type=int, default=4, help="Utterances per step sent through full VOCOS+MWER loop")
    ap.add_argument("--cl-max-frames", type=int, default=650, help="Max 100Hz frames in closed-loop branch (VRAM guard)")
    ap.add_argument("--cl-every", type=int, default=1, help="Run closed-loop branch every N steps")
    ap.add_argument("--prefetch-workers", type=int, default=4, help="Concurrent CPU Parquet/FLAC/LogMel prefetch threads")
    ap.add_argument("--mwer-weight", type=float, default=0.08)
    ap.add_argument("--rnnt-weight", type=float, default=0.04)
    ap.add_argument("--ctc-weight", type=float, default=0.03)
    ap.add_argument("--feat-weight", type=float, default=0.05)
    ap.add_argument("--len-ratio-weight", type=float, default=0.50)
    ap.add_argument("--mwer-beam", type=int, default=4)
    ap.add_argument("--mwer-tau", type=float, default=1.0)
    ap.add_argument("--no-vocoder-roundtrip", action="store_true")
    ap.add_argument("--qat-int8", action="store_true", help="Enable Stage 3B exact per-row INT8 QAT")
    ap.add_argument("--mcr-weight", type=float, default=0.5)
    ap.add_argument("--prosody-ss-prob", type=float, default=0.35)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--amp-dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--streamsync-hub", default="")
    ap.add_argument("--streamsync-worker-id", default="")
    ap.add_argument("--streamsync-frags", type=int, default=4)
    ap.add_argument("--streamsync-h-frag", type=int, default=8)
    ap.add_argument("--worker-rank", type=int, default=0)
    ap.add_argument("--worker-world", type=int, default=1)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--keep-last", type=int, default=3)
    ap.add_argument("--max-wall-sec", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=2027)
    a = ap.parse_args()

    device = _resolve_device(a.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(a.seed + a.worker_rank)
    os.makedirs(a.out, exist_ok=True)

    spk_json = os.path.join(a.cache_dir, "speakers.json")
    with open(spk_json, encoding="utf-8") as fh:
        num_spk = max(int(json.load(fh)["num_speakers"]), 1)

    cfg = dataclasses.replace(ACOUSTIC_PRESETS[a.preset], num_speakers=num_spk)
    model = XsrAcousticModel(cfg).to(device)
    cmvn_p = os.path.join(a.cache_dir, "global_cmvn.npz")
    if os.path.exists(cmvn_p):
        z = np.load(cmvn_p)
        model.set_cmvn(torch.from_numpy(z["mean"]), torch.from_numpy(z["istd"]))

    # Load warm weights (with safe speaker-table expansion if needed)
    if a.init_weights:
        if not os.path.exists(a.init_weights):
            raise FileNotFoundError(f"--init-weights not found: {a.init_weights}")
        ck = torch.load(a.init_weights, map_location=device, weights_only=False)
        src_sd = ck.get("ema", ck["model"])
        cur_sd = model.state_dict()
        loaded = {}
        for k, v in src_sd.items():
            if k in cur_sd and cur_sd[k].shape == v.shape:
                loaded[k] = v
            elif k == "spk_emb.weight" and k in cur_sd and v.shape[0] <= cur_sd[k].shape[0]:
                w_new = cur_sd[k].clone()
                w_new[: v.shape[0]] = v.to(device=w_new.device, dtype=w_new.dtype)
                if v.shape[0] < w_new.shape[0]:
                    torch.nn.init.normal_(w_new[v.shape[0] :], mean=0.0, std=float(v.float().std().item()) or 0.02)
                loaded[k] = w_new
        model.load_state_dict(loaded, strict=False)
        print(
            f"[closed_loop] Warm-started {len(loaded)}/{len(cur_sd)} tensors from {a.init_weights} "
            f"(step={ck.get('step', 0)})",
            flush=True,
        )
    elif not a.streamsync_hub:
        raise ValueError("--init-weights is required unless joining a --streamsync-hub")

    if a.qat_int8:
        n_qat = len(apply_int8_qat(model))
        print(f"[closed_loop] Enabled exact per-row INT8 QAT on {n_qat} Linear layers!", flush=True)

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    # Load frozen VOCOS_M_LA2 / VOCOS_S for differentiable waveform round-trip
    vck = torch.load(a.vocoder_ckpt, map_location=device, weights_only=False)
    vocoder = XsrVocos(VocosConfig(**vck["cfg"])).to(device).eval()
    vocoder.load_state_dict(vck.get("gen_ema", vck["gen"]))
    for p in vocoder.parameters():
        p.requires_grad_(False)

    # Load frozen full JSR critic (CTC + RNN-T TTS-MWER + 3-layer Speech LPIPS)
    critic = JsrAsrCritic(
        a.jsr_critic_ckpt, a.jsr_ctc_tok, rnnt_tokenizer_path=a.jsr_rnnt_tok
    ).to(device).eval()
    logmel_diff = LogMel(differentiable=True).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.02)

    sync_client = None
    if a.streamsync_hub:
        import socket as _sock

        from xsr.streamsync import StreamSyncClient

        wid = a.streamsync_worker_id or f"{_sock.gethostname()}-cl-{a.worker_rank}"
        sync_client = StreamSyncClient(
            hub_addr=a.streamsync_hub,
            model=model,
            worker_id=wid,
            n_frags=a.streamsync_frags,
            h_frag=a.streamsync_h_frag,
        )
        ema.load_state_dict(model.state_dict())

    stream = AcousticParquetStream(
        parquet_root=a.parquet_root,
        splits=a.splits,
        mfa_path=a.mfa,
        speakers_json=spk_json,
        f0_cache_path=os.path.join(a.cache_dir, "f0_energy.npz"),
        batch_seconds=a.batch_seconds,
        max_batch_size=a.max_batch_size,
        seed=a.seed,
        rank=a.worker_rank,
        world_size=max(1, a.worker_world),
        hard_uids_path=a.hard_uids,
        hard_mix_ratio=a.hard_mix_ratio,
        prefetch_workers=a.prefetch_workers,
        pin_memory=(device.type == "cuda"),
    )
    it = iter(stream)

    use_amp = a.amp_dtype != "fp32" and device.type in ("cuda", "mps")
    amp_dtype = torch.bfloat16 if a.amp_dtype == "bf16" else (torch.float16 if a.amp_dtype == "fp16" else torch.float32)

    print(
        f"[closed_loop] START preset={a.preset} qat={a.qat_int8} vocos_la={vocoder.lookahead} "
        f"rnnt_mwer={critic.has_rnnt} w_mwer={a.mwer_weight} w_rnnt={a.rnnt_weight} "
        f"cl_utts={a.cl_max_utts} device={device} hub={a.streamsync_hub or 'off'}",
        flush=True,
    )

    t_start = time.time()
    t_log = t_start
    total_frames = 0
    chunk_modes = [0, 4, 8, 16]
    text_chunk_modes = [0, 8]
    ss_rng = np.random.default_rng(a.seed + a.worker_rank * 3571)
    metrics_path = os.path.join(a.out, "metrics.jsonl")

    for step in range(a.steps):
        batch = next(it).to(device)
        batch_frames = int(batch.mel_lens.sum().item())
        lr_step = (
            max(step, sync_client.hub_total_syncs * a.streamsync_h_frag)
            if sync_client is not None
            else step
        )
        lr = _cosine_lr(lr_step, a.steps, min(a.warmup, a.steps // 5), a.lr, lr_min=5e-6)
        for pg in opt.param_groups:
            pg["lr"] = lr

        chunk = chunk_modes[step % len(chunk_modes)]
        t_chunk = text_chunk_modes[step % len(text_chunk_modes)]
        jsr_chunk = 4 if (step % 2 == 1) else 0  # Alternate offline (0) & 160 ms streaming (4) JSR!
        use_ss = float(ss_rng.random()) < a.prosody_ss_prob

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            # 1. Anchor Branch (Teacher-Forced MCR-TTS + Prosody SS + Speech LPIPS)
            sc = chunk if chunk > 0 else 4
            stc = t_chunk if t_chunk > 0 else 8
            anc = mcr_tts_losses(
                model, batch, stream_chunk=sc, stream_text_chunk=stc,
                mcr_weight=a.mcr_weight, use_pred_prosody=use_ss,
            )
            j_anc = critic.losses(anc["mel_raw"], batch.mels, batch.mel_lens, texts=batch.texts)
            loss = anc["loss"] + a.feat_weight * j_anc["l_jsr_feat"] + a.ctc_weight * j_anc["l_jsr_ctc"]

            # 2. Closed-Loop End-to-End Branch (Soft-LR -> VOCOS_M_LA2 -> Noise -> JSR RNN-T TTS-MWER!)
            mwer_v, rnnt_v, ctc_cl_v, beam_wer_v, len_r_v = 0.0, 0.0, 0.0, 0.0, 0.0
            if (step % max(1, a.cl_every)) == 0:
                cl_res = closed_loop_step(
                    model=model,
                    vocoder=vocoder,
                    critic=critic,
                    logmel_diff=logmel_diff,
                    batch=batch,
                    chunk=sc,
                    text_chunk=stc,
                    jsr_chunk=jsr_chunk,
                    use_mwer=a.mwer_weight > 0.0,
                    mwer_beam=a.mwer_beam,
                    mwer_tau=a.mwer_tau,
                    cl_max_utts=a.cl_max_utts,
                    cl_max_frames=a.cl_max_frames,
                    anti_gaming_noise=True,
                    use_vocoder_roundtrip=not a.no_vocoder_roundtrip,
                )
                loss = (
                    loss
                    + a.mwer_weight * cl_res["l_jsr_mwer"]
                    + a.rnnt_weight * cl_res["l_jsr_rnnt"]
                    + a.ctc_weight * cl_res["l_jsr_ctc"]
                    + a.len_ratio_weight * cl_res["l_len_ratio"]
                )
                mwer_v = float(cl_res["l_jsr_mwer"].detach().item())
                rnnt_v = float(cl_res["l_jsr_rnnt"].detach().item())
                ctc_cl_v = float(cl_res["l_jsr_ctc"].detach().item())
                beam_wer_v = float(cl_res["beam_wer_pct"].item())
                len_r_v = float(cl_res["l_len_ratio"].detach().item())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        total_frames += batch_frames
        if sync_client is not None:
            sync_client.step_end(step, n_frames=batch_frames)
        _ema_update(ema, model, decay=min(0.998, (step + 1) / (step + 10.0)))

        elapsed = time.time() - t_start
        wall_done = a.max_wall_sec > 0.0 and elapsed >= a.max_wall_sec
        if (step + 1) % a.log_every == 0 or step == 0 or step + 1 == a.steps or wall_done:
            dt = time.time() - t_log
            t_log = time.time()
            rec = {
                "step": step + 1,
                "lr": round(lr, 7),
                "loss": round(float(loss.item()), 4),
                "l1_post": round(float(anc["l1_post"].item()), 4),
                "l_dur": round(float(anc["l_dur"].item()), 4),
                "l_mwer": round(mwer_v, 4),
                "l_rnnt": round(rnnt_v, 4),
                "l_ctc_cl": round(ctc_cl_v, 4),
                "l_feat": round(float(j_anc["l_jsr_feat"].detach().item()), 4),
                "len_err": round(len_r_v, 4),
                "jsr_beam_wer": round(beam_wer_v, 2),
                "jsr_chunk": jsr_chunk,
                "audio_h": round(total_frames / 360000.0, 3),
                "sec": round(dt, 2),
            }
            if sync_client is not None:
                rec["syncs"] = sync_client.syncs_completed
                rec["reconn"] = sync_client.reconnects
            print(f"[closed_loop] {json.dumps(rec)}", flush=True)
            with open(metrics_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

        if (step + 1) % a.save_every == 0 or step + 1 == a.steps or wall_done:
            ck_path = os.path.join(a.out, f"ckpt_{step + 1:07d}.pt")
            tmp = ck_path + ".tmp"
            torch.save(
                {
                    "step": step + 1,
                    "preset": a.preset,
                    "cfg": cfg.to_dict(),
                    "qat_int8": bool(a.qat_int8),
                    "model": model.state_dict(),
                    "ema": ema.state_dict(),
                },
                tmp,
            )
            os.replace(tmp, ck_path)
            with open(os.path.join(a.out, "latest.txt"), "w", encoding="utf-8") as fh:
                fh.write(os.path.basename(ck_path) + "\n")
            latest = os.path.join(a.out, "latest.pt")
            try:
                if os.path.islink(latest) or os.path.exists(latest):
                    os.remove(latest)
                os.symlink(os.path.basename(ck_path), latest)
            except OSError:
                import shutil

                shutil.copy2(ck_path, latest)
            if a.keep_last > 0:
                import glob as _glob

                for p_old in sorted(_glob.glob(os.path.join(a.out, "ckpt_*.pt")))[: -a.keep_last]:
                    try:
                        os.remove(p_old)
                    except OSError:
                        pass
        if wall_done:
            break

    if sync_client is not None:
        sync_client.close()


if __name__ == "__main__":
    main()
