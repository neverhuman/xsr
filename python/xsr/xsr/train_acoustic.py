"""Stage 2: Acoustic Model Training (D0 1-speaker overfit gate & full 460h/960h multi-speaker).

Mirrors JSR's multi-chunk training (`chunk_modes = (0, 4, 8)`): one single weight artifact runs
both 160 ms streaming synthesis (`chunk=4`) and full-utterance offline batch synthesis (`chunk=0`).
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from xsr.data import AcousticParquetStream
from xsr.audio_profile import AUDIO_PROFILES, LEGACY
from xsr.g2p import PROSODY_VOCAB_SIZE
from xsr.models.acoustic import ACOUSTIC_PRESETS, XsrAcousticModel
from xsr.models.vocos import VocosConfig, XsrVocos

JSR_DATA = os.environ.get("JSR_DATA", "/mnt/xbabe3-external/jsr")
XSR_DATA = os.environ.get("XSR_DATA", "/mnt/xbabe3-external/xsr")


def _resolve_device(req: str) -> torch.device:
    if req == "cuda":
        return torch.device("cuda")
    if req == "mps":
        return torch.device("mps")
    if req == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _init_ddp(req_device: str = "auto") -> tuple[int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        dev = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        return rank, world, dev
    return 0, 1, _resolve_device(req_device)


def _cosine_lr(step: int, total: int, warmup: int, lr_max: float, lr_min: float = 1e-6) -> float:
    if step < warmup:
        return lr_max * (step + 1) / max(1, warmup)
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * p))


@torch.no_grad()
def _ema_update(ema: torch.nn.Module, src: torch.nn.Module, decay: float) -> None:
    for pe, ps in zip(ema.parameters(), src.parameters(), strict=True):
        pe.mul_(decay).add_(ps.float(), alpha=1.0 - decay)
    for be, bs in zip(ema.buffers(), src.buffers(), strict=True):
        be.copy_(bs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", default="XSR_S_MR", choices=list(ACOUSTIC_PRESETS))
    ap.add_argument("--audio-profile", choices=AUDIO_PROFILES, default="v1")
    ap.add_argument("--punctuation-prosody", action="store_true")
    ap.add_argument("--voiced-f0-only", action="store_true")
    ap.add_argument("--uid-list", default="", help="One selected training utterance ID per line")
    ap.add_argument("--splits", nargs="+", default=["train.clean.100", "train.clean.360"])
    ap.add_argument("--parquet-root", default=os.path.join(JSR_DATA, "corpora/librispeech/hf_parquet/all"))
    ap.add_argument("--mfa", default=os.path.join(JSR_DATA, "h48-latency/data/mfa_train960_v1/mfa_phones_train960_v1.npz"))
    ap.add_argument("--cache-dir", default=os.path.join(XSR_DATA, "cache/libri460_v1"))
    ap.add_argument("--vocoder-ckpt", default="", help="Optional Stage 1 Vocos ckpt for sample WAVs")
    ap.add_argument("--out", default=os.path.join(XSR_DATA, "runs/acoustic_s_mr_libri460"))
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--batch-seconds", type=float, default=120.0)
    ap.add_argument("--max-batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--chunk-modes", type=int, nargs="+", default=[0, 4, 8, 16])
    ap.add_argument("--text-chunk-modes", type=int, nargs="+", default=[0, 8])
    ap.add_argument("--mcr-weight", type=float, default=0.5, help="MCR-TTS full->stream distillation weight")
    ap.add_argument("--mcr-start", type=int, default=10_000, help="step to enable two-view MCR-TTS")
    ap.add_argument("--d0-speaker", action="store_true", help="D0 single-speaker overfit gate")
    ap.add_argument("--d0-max-utts", type=int, default=64)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--keep-last", type=int, default=3, help="rolling checkpoint cap to prevent disk overrun")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--resume", default="")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--amp-dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--streamsync-hub", default="", help="host:port of XSR-StreamSync hub")
    ap.add_argument("--streamsync-worker-id", default="", help="unique worker name for hub")
    ap.add_argument("--streamsync-frags", type=int, default=4)
    ap.add_argument("--streamsync-h-frag", type=int, default=8)
    ap.add_argument("--worker-rank", type=int, default=0, help="data shard rank (for multi-host StreamSync)")
    ap.add_argument("--worker-world", type=int, default=1, help="total data shard workers")
    ap.add_argument("--max-wall-sec", type=float, default=0.0, help=">0 stops cleanly after N wall seconds")
    ap.add_argument("--jsr-critic-ckpt", default="", help="Frozen ~/jsr/ PyTorch ASR ckpt for differentiable CTC+LPIPS loss")
    ap.add_argument("--jsr-tokenizer", default=os.path.join(JSR_DATA, "tokenizers/librispeech_train_bpe1024.model"))
    ap.add_argument("--jsr-ctc-weight", type=float, default=0.10)
    ap.add_argument("--jsr-feat-weight", type=float, default=0.25)
    ap.add_argument("--jsr-start", type=int, default=5000, help="step to ramp in JSR ASR critic")
    ap.add_argument("--jsr-ramp", type=int, default=3000, help="linear ramp steps for JSR ASR critic")
    ap.add_argument("--init-weights", default="", help="Warm-start model weights (supports expanding spk_emb!)")
    ap.add_argument("--prosody-ss-prob", type=float, default=0.30, help="Prosody scheduled-sampling probability")
    ap.add_argument("--prosody-ss-start", type=int, default=1000, help="Step to enable prosody scheduled sampling")
    ap.add_argument("--sync-lr-from-hub", action="store_true", help="Align cosine LR schedule across StreamSync workers via hub_total_syncs")
    ap.add_argument("--hard-uids", default="", help="Optional xbabe0 hard_uids.json for active hard-utterance upsampling")
    ap.add_argument("--hard-mix-ratio", type=float, default=0.25, help="Fraction of hard utterances to upsample 3x")
    a = ap.parse_args()

    rank, world, device = _init_ddp(a.device)
    data_rank = rank if world > 1 else a.worker_rank
    data_world = world if world > 1 else max(1, a.worker_world)
    torch.manual_seed(a.seed + data_rank)
    if rank == 0:
        os.makedirs(a.out, exist_ok=True)
        os.makedirs(os.path.join(a.out, "samples"), exist_ok=True)

    spk_json = os.path.join(a.cache_dir, "speakers.json")
    with open(spk_json, encoding="utf-8") as fh:
        spk_meta = json.load(fh)
    num_spk = max(int(spk_meta["num_speakers"]), 1)
    only_spk = int(spk_meta["speakers"][0]["speaker_id"]) if a.d0_speaker else None

    base_cfg = ACOUSTIC_PRESETS[a.preset]
    profile = AUDIO_PROFILES[a.audio_profile]
    if profile != LEGACY and a.jsr_critic_ckpt:
        ap.error("the aligned JSR mel critic requires v1 features")
    cfg = dataclasses.replace(
        base_cfg, num_speakers=num_spk, n_mels=profile.n_mels,
        vocab_size=PROSODY_VOCAB_SIZE if a.punctuation_prosody else base_cfg.vocab_size,
        punctuation_prosody=a.punctuation_prosody,
    )
    if a.d0_speaker:
        cfg = dataclasses.replace(
            cfg,
            text_enc=dataclasses.replace(cfg.text_enc, dropout=0.0),
            decoder=dataclasses.replace(cfg.decoder, dropout=0.0),
        )

    model = XsrAcousticModel(cfg).to(device)
    cmvn_path = os.path.join(a.cache_dir, "global_cmvn.npz")
    if os.path.exists(cmvn_path):
        z = np.load(cmvn_path)
        model.set_cmvn(torch.from_numpy(z["mean"]), torch.from_numpy(z["istd"]))

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01)

    step0 = 0
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck.get("ema", ck["model"]))
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        step0 = int(ck.get("step", 0))
    elif a.init_weights and os.path.exists(a.init_weights):
        ck = torch.load(a.init_weights, map_location=device, weights_only=False)
        src_sd = ck.get("ema", ck["model"])
        cur_sd = model.state_dict()
        loaded_sd = {}
        for k, v in src_sd.items():
            if k in cur_sd and cur_sd[k].shape == v.shape:
                loaded_sd[k] = v
            elif k == "phone_emb.weight" and a.punctuation_prosody and v.shape[0] == PROSODY_VOCAB_SIZE - 2:
                loaded_sd[k] = torch.cat((v, v[3:4], v[3:4]), dim=0)
            elif k == "spk_emb.weight" and k in cur_sd and v.shape[1] == cur_sd[k].shape[1] and v.shape[0] <= cur_sd[k].shape[0]:
                # Preserve original speaker embeddings verbatim & init appended 960h speakers with matched std!
                w_new = cur_sd[k].clone()
                old_n = v.shape[0]
                w_new[:old_n] = v.to(device=w_new.device, dtype=w_new.dtype)
                if old_n < w_new.shape[0]:
                    std = float(v.float().std().item()) or 0.02
                    torch.nn.init.normal_(w_new[old_n:], mean=0.0, std=std)
                loaded_sd[k] = w_new
                if rank == 0:
                    print(f"[train_acoustic] Expanded spk_emb {old_n} -> {w_new.shape[0]} (preserved 0..{old_n-1})", flush=True)
        model.load_state_dict(loaded_sd, strict=False)
        ema.load_state_dict(model.state_dict())
        if rank == 0:
            print(f"[train_acoustic] Warm-started weights from {a.init_weights}", flush=True)

    model_m = (
        DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
        if world > 1
        else model
    )

    vocoder = None
    if rank == 0 and a.vocoder_ckpt and os.path.exists(a.vocoder_ckpt):
        vck = torch.load(a.vocoder_ckpt, map_location=device, weights_only=False)
        vocoder = XsrVocos(VocosConfig(**vck["cfg"])).to(device).eval()
        vocoder.load_state_dict(vck.get("gen_ema", vck["gen"]))

    jsr_critic = None
    if a.jsr_critic_ckpt and os.path.exists(a.jsr_critic_ckpt) and os.path.exists(a.jsr_tokenizer):
        from xsr.jsr_critic import JsrAsrCritic

        jsr_critic = JsrAsrCritic(a.jsr_critic_ckpt, a.jsr_tokenizer).to(device).eval()
        if rank == 0:
            print(
                f"[train_acoustic] Loaded frozen JsrAsrCritic ({a.jsr_critic_ckpt}) "
                f"w_ctc={a.jsr_ctc_weight} w_feat={a.jsr_feat_weight} start={a.jsr_start} ramp={a.jsr_ramp}",
                flush=True,
            )

    sync_client = None
    if a.streamsync_hub:
        import socket as _sock

        from xsr.streamsync import StreamSyncClient

        wid = a.streamsync_worker_id or f"{_sock.gethostname()}-{device.type}-{data_rank}"
        sync_client = StreamSyncClient(
            hub_addr=a.streamsync_hub,
            model=model,
            worker_id=wid,
            n_frags=a.streamsync_frags,
            h_frag=a.streamsync_h_frag,
        )
        # Ensure EMA starts from the exact hub-synced initial weights!
        ema.load_state_dict(model.state_dict())

    stream = AcousticParquetStream(
        profile=profile,
        punctuation_prosody=cfg.punctuation_prosody,
        allowed_uids=set(Path(a.uid_list).read_text(encoding="utf-8").splitlines()) if a.uid_list else None,
        parquet_root=a.parquet_root,
        splits=a.splits,
        mfa_path=a.mfa,
        speakers_json=spk_json,
        f0_cache_path=os.path.join(a.cache_dir, "f0_energy.npz"),
        batch_seconds=a.batch_seconds,
        max_batch_size=a.max_batch_size,
        seed=a.seed,
        rank=data_rank,
        world_size=data_world,
        only_speaker_id=only_spk,
        max_utts=a.d0_max_utts if a.d0_speaker else 0,
        hard_uids_path=a.hard_uids,
        hard_mix_ratio=a.hard_mix_ratio,
    )
    it = iter(stream)

    if a.amp_dtype == "fp32":
        use_amp, amp_dtype = False, torch.float32
    elif a.amp_dtype == "bf16":
        use_amp, amp_dtype = device.type in ("cuda", "mps"), torch.bfloat16
    elif a.amp_dtype == "fp16":
        use_amp, amp_dtype = device.type in ("cuda", "mps"), torch.float16
    else:
        use_amp = device.type in ("cuda", "mps")
        amp_dtype = torch.bfloat16

    if rank == 0:
        print(
            f"[train_acoustic] preset={a.preset} params={model.num_params()/1e6:.2f}M "
            f"speakers={num_spk} d0={a.d0_speaker} (spk={only_spk}) chunks={a.chunk_modes} "
            f"device={device} amp={amp_dtype if use_amp else 'fp32'} "
            f"streamsync={a.streamsync_hub or 'off'} data={data_rank}/{data_world} "
            f"step0={step0} target={a.steps}",
            flush=True,
        )

    t_start = time.time()
    t_log = t_start
    total_frames = 0
    metrics_path = os.path.join(a.out, "metrics.jsonl")
    chunk_modes = list(a.chunk_modes)
    text_chunk_modes = list(a.text_chunk_modes)

    ss_rng = np.random.default_rng(a.seed + data_rank * 7919)

    for step in range(step0, a.steps):
        batch = next(it).to(device)
        batch_frames = int(batch.mel_lens.sum().item())
        lr_step = (
            max(step, sync_client.hub_total_syncs * a.streamsync_h_frag)
            if (sync_client is not None and a.sync_lr_from_hub)
            else step
        )
        lr = _cosine_lr(lr_step, a.steps, min(a.warmup, a.steps // 5), a.lr)
        for pg in opt.param_groups:
            pg["lr"] = lr
        chunk = chunk_modes[step % len(chunk_modes)]
        t_chunk = text_chunk_modes[step % len(text_chunk_modes)]
        use_pred_prosody = (
            a.prosody_ss_prob > 0.0
            and step >= a.prosody_ss_start
            and float(ss_rng.random()) < a.prosody_ss_prob
        )

        opt.zero_grad(set_to_none=True)
        use_mcr = a.mcr_weight > 0.0 and step >= a.mcr_start and world == 1
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            if use_mcr:
                from xsr.mcr_tts import mcr_tts_losses

                sc = chunk if chunk > 0 else 4
                stc = t_chunk if t_chunk > 0 else 8
                res = mcr_tts_losses(
                    model,
                    batch,
                    stream_chunk=sc,
                    stream_text_chunk=stc,
                    mcr_weight=a.mcr_weight,
                    use_pred_prosody=use_pred_prosody,
                    voiced_f0_only=a.voiced_f0_only,
                )
            elif world == 1:
                res = model.losses(
                    batch, chunk=chunk, text_chunk=t_chunk, use_pred_prosody=use_pred_prosody,
                    voiced_f0_only=a.voiced_f0_only,
                )
            else:
                res = _ddp_losses(model_m, batch, chunk, t_chunk, voiced_f0_only=a.voiced_f0_only)
            loss = res["loss"]
            l_jsr_ctc_val, l_jsr_feat_val = 0.0, 0.0
            if jsr_critic is not None and step >= a.jsr_start and "mel_raw" in res:
                ramp = min(1.0, (step - a.jsr_start + 1) / max(1, a.jsr_ramp))
                jres = jsr_critic.losses(
                    res["mel_raw"], batch.mels, batch.mel_lens, texts=batch.texts
                )
                l_jsr_ctc_val = float(jres["l_jsr_ctc"].detach().item())
                l_jsr_feat_val = float(jres["l_jsr_feat"].detach().item())
                loss = loss + ramp * (
                    a.jsr_ctc_weight * jres["l_jsr_ctc"] + a.jsr_feat_weight * jres["l_jsr_feat"]
                )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        total_frames += batch_frames
        if sync_client is not None:
            sync_client.step_end(step, n_frames=batch_frames)
        _ema_update(ema, model, decay=min(0.999, (step + 1) / (step + 10.0)))

        elapsed = time.time() - t_start
        wall_done = a.max_wall_sec > 0.0 and elapsed >= a.max_wall_sec

        if rank == 0 and ((step + 1) % a.log_every == 0 or step == step0 or step + 1 == a.steps or wall_done):
            dt = time.time() - t_log
            t_log = time.time()
            rec = {
                "step": step + 1,
                "chunk": chunk,
                "lr": round(lr, 7),
                "loss": round(float(loss.item()), 4),
                "l1_pre": round(float(res["l1_pre"].item()), 4),
                "l1_post": round(float(res["l1_post"].item()), 4),
                "l_delta": round(float(res.get("l_delta", torch.tensor(0.0)).item()), 4),
                "l_dur": round(float(res["l_dur"].item()), 4),
                "l_f0": round(float(res["l_f0"].item()), 4),
                "l_vuv": round(float(res["l_vuv"].item()), 4),
                "l_e": round(float(res["l_e"].item()), 4),
                "l_jsr_ctc": round(l_jsr_ctc_val, 4),
                "l_jsr_feat": round(l_jsr_feat_val, 4),
                "bal": round(float(res["balancer"].item()), 4),
                "audio_h": round(total_frames / 360000.0, 4),
                "elapsed": round(elapsed, 2),
                "sec": round(dt, 2),
            }
            if sync_client is not None:
                rec["syncs"] = sync_client.syncs_completed
                rec["reconn"] = sync_client.reconnects
                rec["conn"] = int(sync_client.connected)
                rec["rtt_ms"] = round(sync_client.last_rtt_ms, 1)
            print(f"[acoustic] {json.dumps(rec)}", flush=True)
            with open(metrics_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

        if rank == 0 and ((step + 1) % a.save_every == 0 or step + 1 == a.steps or wall_done):
            ck_path = os.path.join(a.out, f"ckpt_{step + 1:07d}.pt")
            tmp = ck_path + ".tmp"
            torch.save(
                {
                    "step": step + 1,
                    "preset": a.preset,
                    "cfg": cfg.to_dict(),
                    "model": model.state_dict(),
                    "ema": ema.state_dict(),
                    "opt": opt.state_dict(),
                },
                tmp,
            )
            os.replace(tmp, ck_path)
            latest = os.path.join(a.out, "latest.pt")
            with open(os.path.join(a.out, "latest.txt"), "w", encoding="utf-8") as fh:
                fh.write(os.path.basename(ck_path) + "\n")
            try:
                if os.path.islink(latest) or os.path.exists(latest):
                    os.remove(latest)
                os.symlink(os.path.basename(ck_path), latest)
            except OSError:
                import shutil

                shutil.copy2(ck_path, latest)
            if a.keep_last > 0:
                import glob as _glob

                old = sorted(_glob.glob(os.path.join(a.out, "ckpt_*.pt")))
                for p_old in old[: max(0, len(old) - a.keep_last)]:
                    try:
                        os.remove(p_old)
                    except OSError:
                        pass

            if vocoder is not None:
                with torch.no_grad():
                    out_inf = ema(
                        phone_ids=batch.phone_ids[:1],
                        phone_lens=batch.phone_lens[:1],
                        speaker_ids=batch.speaker_ids[:1],
                        chunk=4,
                    )
                    n100 = int(out_inf["len_100"][0].item())
                    wav_syn = vocoder(out_inf["mel_raw"][:, :n100], prosody=out_inf["vocoder_prosody"][:, :n100]).float().cpu().numpy()[0]
                    sf.write(
                        os.path.join(a.out, "samples", f"step_{step + 1:07d}_c4.wav"),
                        np.clip(wav_syn, -1, 1),
                        profile.sample_rate,
                    )

        if wall_done:
            break

    if sync_client is not None:
        sync_client.close()
    if world > 1:
        dist.destroy_process_group()


def _ddp_losses(model_ddp: DDP, batch, chunk: int, text_chunk: int = 8, *, voiced_f0_only=False):
    # Route through DDP.forward so gradient buckets synchronize properly.
    out = model_ddp(
        phone_ids=batch.phone_ids,
        phone_lens=batch.phone_lens,
        speaker_ids=batch.speaker_ids,
        durs_100=batch.durs_100,
        log_f0=batch.log_f0,
        vuv=batch.vuv,
        log_e=batch.log_e,
        chunk=chunk,
        text_chunk=text_chunk,
        return_balancer=True,
    )
    m = model_ddp.module
    with torch.autocast(device_type=batch.mels.device.type, enabled=False):
        target_norm = m.cmvn(batch.mels.float())
        T = target_norm.shape[1]
        mel_mask = (torch.arange(T, device=target_norm.device)[None] < batch.mel_lens[:, None]).float()
        denom_mel = mel_mask.sum().clamp(min=1.0) * target_norm.shape[-1]
        l1_pre = ((out["mel_pre_norm"][:, :T].float() - target_norm).abs() * mel_mask[..., None]).sum() / denom_mel
        l1_post = ((out["mel_post_norm"][:, :T].float() - target_norm).abs() * mel_mask[..., None]).sum() / denom_mel
        l2_post = (((out["mel_post_norm"][:, :T].float() - target_norm) ** 2) * mel_mask[..., None]).sum() / denom_mel
        U = batch.phone_ids.shape[1]
        txt_mask = (torch.arange(U, device=target_norm.device)[None] < batch.phone_lens[:, None]).float()
        l_dur = (((out["log_dur_pred"].float() - torch.log1p(batch.durs_100.float())) ** 2) * txt_mask).sum() / txt_mask.sum().clamp(min=1.0)
        denom_f = mel_mask.sum().clamp(min=1.0)
        f0_mask = mel_mask * batch.vuv.float() if voiced_f0_only else mel_mask
        l_f0 = (((out["f0_pred"][:, :T].float() - batch.log_f0.float()) ** 2) * f0_mask).sum() / f0_mask.sum().clamp(min=1.0)
        l_vuv = (torch.nn.functional.binary_cross_entropy_with_logits(out["vuv_logit"][:, :T].float(), batch.vuv.float(), reduction="none") * mel_mask).sum() / denom_f
        l_e = (((out["e_pred"][:, :T].float() - batch.log_e.float()) ** 2) * mel_mask).sum() / denom_f
        bal = out["balancer"].float()
        total = l1_pre + l1_post + 0.5 * l2_post + l_dur + 0.5 * (l_f0 + 0.5 * l_vuv) + 0.5 * l_e + 0.05 * bal
    return {
        "loss": total,
        "l1_pre": l1_pre.detach(),
        "l1_post": l1_post.detach(),
        "l_dur": l_dur.detach(),
        "l_f0": l_f0.detach(),
        "l_vuv": l_vuv.detach(),
        "l_e": l_e.detach(),
        "balancer": bal.detach(),
    }


if __name__ == "__main__":
    main()
