"""Seeded, duration-bucketed LibriSpeech parquet dataloaders for XSR Vocoder & Acoustic training.

Reads directly from `/mnt/xbabe3-external/jsr/corpora/librispeech/hf_parquet/all/` without
duplicating audio on disk, paired with `mfa_phones_train960_v1.npz` and our prebuilt F0/energy cache.
"""
from __future__ import annotations

import glob
import io
import json
import os
import queue
import threading
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

from xsr.audio_profile import AudioProfile, LEGACY
from xsr.features import (
    LogMel,
    extract_f0_energy,
    make_logmel,
    pcm_to_float,
)
from xsr.g2p import PAD_ID, MfaPhoneStore


def parquet_shards(root: str, split: str) -> list[str]:
    nested = sorted(glob.glob(os.path.join(root, split, "*.parquet")))
    return nested or sorted(glob.glob(os.path.join(root, f"{split}-*.parquet")))


def acoustic_rows(shard: str):
    """Yield utterance ID, transcript, speaker and encoded audio in shard order."""
    pf = pq.ParquetFile(shard)
    columns = (
        ["utt_id", "text", "speaker_id", "audio_flac"]
        if "audio_flac" in pf.schema_arrow.names
        else ["id", "text", "speaker_id", "audio"]
    )
    for batch in pf.iter_batches(columns=columns, batch_size=128):
        # Arrow preserves on-disk order, which can differ from projection order.
        values = [batch.column(batch.schema.get_field_index(c)).to_pylist() for c in columns]
        for uid, text, speaker, audio in zip(*values, strict=True):
            yield uid, text, int(speaker), audio["bytes"] if isinstance(audio, dict) else audio


class F0EnergyCache:
    """Fast lookup of precomputed 100 Hz (log_f0, vuv, log_e) from `prep_cache.py`."""

    def __init__(self, npz_path: str, profile: AudioProfile = LEGACY):
        z = np.load(npz_path, allow_pickle=False)
        if (int(z.get("sample_rate", LEGACY.sample_rate)), int(z.get("hop_samples", LEGACY.hop_samples))) != (profile.sample_rate, profile.hop_samples):
            raise ValueError(f"F0 cache geometry does not match training profile: {npz_path}")
        self.index = {u.decode("ascii"): i for i, u in enumerate(z["uids"])}
        self.offsets = z["offsets"]
        self.log_f0 = z["log_f0"]
        self.vuv = z["vuv"]
        self.log_e = z["log_e"]

    def get(self, uid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        i = self.index.get(uid)
        if i is None:
            return None
        lo, hi = int(self.offsets[i]), int(self.offsets[i + 1])
        return (
            self.log_f0[lo:hi].astype(np.float32),
            self.vuv[lo:hi].astype(np.float32),
            self.log_e[lo:hi].astype(np.float32),
        )


@dataclass
class AcousticBatch:
    uids: list[str]
    phone_ids: torch.Tensor     # (B, U) int64
    phone_lens: torch.Tensor    # (B,) int64
    durs_100: torch.Tensor      # (B, U) int64  (sum == mel_lens)
    speaker_ids: torch.Tensor   # (B,) int64
    mels: torch.Tensor          # (B, T_100, 80) float32 (raw log-mel; model applies GlobalCMVN)
    mel_lens: torch.Tensor      # (B,) int64
    log_f0: torch.Tensor        # (B, T_100) float32
    vuv: torch.Tensor           # (B, T_100) float32
    log_e: torch.Tensor         # (B, T_100) float32
    wavs: list[torch.Tensor] | None = None  # optional raw waveforms for Stage 3 E2E
    texts: list[str] | None = None          # raw transcripts for differentiable JSR CTC critic

    def pin_memory(self) -> AcousticBatch:
        return AcousticBatch(
            uids=self.uids,
            phone_ids=self.phone_ids.pin_memory(),
            phone_lens=self.phone_lens.pin_memory(),
            durs_100=self.durs_100.pin_memory(),
            speaker_ids=self.speaker_ids.pin_memory(),
            mels=self.mels.pin_memory(),
            mel_lens=self.mel_lens.pin_memory(),
            log_f0=self.log_f0.pin_memory(),
            vuv=self.vuv.pin_memory(),
            log_e=self.log_e.pin_memory(),
            wavs=[w.pin_memory() for w in self.wavs] if self.wavs is not None else None,
            texts=self.texts,
        )

    def to(self, device) -> AcousticBatch:
        return AcousticBatch(
            uids=self.uids,
            phone_ids=self.phone_ids.to(device, non_blocking=True),
            phone_lens=self.phone_lens.to(device, non_blocking=True),
            durs_100=self.durs_100.to(device, non_blocking=True),
            speaker_ids=self.speaker_ids.to(device, non_blocking=True),
            mels=self.mels.to(device, non_blocking=True),
            mel_lens=self.mel_lens.to(device, non_blocking=True),
            log_f0=self.log_f0.to(device, non_blocking=True),
            vuv=self.vuv.to(device, non_blocking=True),
            log_e=self.log_e.to(device, non_blocking=True),
            wavs=[w.to(device, non_blocking=True) for w in self.wavs] if self.wavs is not None else None,
            texts=self.texts,
        )


def collate_acoustic(items: list[dict], include_wav: bool = False) -> AcousticBatch:
    B = len(items)
    max_u = max(len(x["phones"]) for x in items)
    max_t = max(x["mel"].shape[0] for x in items)
    # Round T up to multiple of 4 so 100 Hz -> 25 Hz packing is always exact.
    max_t = ((max_t + 3) // 4) * 4

    phone_ids = torch.full((B, max_u), PAD_ID, dtype=torch.long)
    durs_100 = torch.zeros((B, max_u), dtype=torch.long)
    phone_lens = torch.zeros(B, dtype=torch.long)
    speaker_ids = torch.zeros(B, dtype=torch.long)
    mels = torch.zeros((B, max_t, items[0]["mel"].shape[-1]), dtype=torch.float32)
    mel_lens = torch.zeros(B, dtype=torch.long)
    log_f0 = torch.zeros((B, max_t), dtype=torch.float32)
    vuv = torch.zeros((B, max_t), dtype=torch.float32)
    log_e = torch.zeros((B, max_t), dtype=torch.float32)

    for i, x in enumerate(items):
        u = len(x["phones"])
        t = x["mel"].shape[0]
        phone_ids[i, :u] = torch.from_numpy(x["phones"])
        durs_100[i, :u] = torch.from_numpy(x["durs"])
        phone_lens[i] = u
        speaker_ids[i] = x["speaker_idx"]
        mels[i, :t] = x["mel"]
        mel_lens[i] = t
        log_f0[i, :t] = torch.from_numpy(x["log_f0"][:t])
        vuv[i, :t] = torch.from_numpy(x["vuv"][:t])
        log_e[i, :t] = torch.from_numpy(x["log_e"][:t])

    return AcousticBatch(
        uids=[x["uid"] for x in items],
        phone_ids=phone_ids,
        phone_lens=phone_lens,
        durs_100=durs_100,
        speaker_ids=speaker_ids,
        mels=mels,
        mel_lens=mel_lens,
        log_f0=log_f0,
        vuv=vuv,
        log_e=log_e,
        wavs=[x["wav"] for x in items] if include_wav else None,
        texts=[x.get("text", "") for x in items],
    )


class VocoderParquetStream:
    """Infinite seeded random-crop waveform+mel stream for Stage 1 XsrVocos training."""

    def __init__(
        self,
        parquet_root: str,
        splits: list[str],
        crop_frames: int = 128,  # 1.28 s -> 20,720 samples (WIN + 127*HOP)
        past_ctx_frames: int = 0,
        batch_size: int = 16,
        seed: int = 2026,
        rank: int = 0,
        world_size: int = 1,
        max_shards: int = 0,
        prefetch_workers: int = 4,
        sample_rate: int = 16000,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        periodic_hann: bool = False,
        prosody_conditioning: bool = False,
        allowed_uids: set[str] | None = None,
    ):
        self.shards: list[str] = []
        for s in splits:
            self.shards.extend(parquet_shards(parquet_root, s))
        if not self.shards:
            raise FileNotFoundError(f"no shards under {parquet_root} for {splits}")
        if max_shards > 0:
            self.shards = self.shards[:max_shards]
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.win_length = int(win_length)
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)
        self.periodic_hann = bool(periodic_hann)
        self.prosody_conditioning = prosody_conditioning
        self.allowed_uids = allowed_uids
        self.profile = AudioProfile(self.sample_rate, self.hop_length, self.win_length,
                                    self.win_length, self.n_fft, self.n_mels, self.periodic_hann)
        self.crop_frames = crop_frames
        self.past_ctx_frames = max(0, int(past_ctx_frames))
        self.total_frames = crop_frames + self.past_ctx_frames
        self.crop_samples = self.win_length + (self.total_frames - 1) * self.hop_length
        self.batch_size = batch_size
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.prefetch_workers = max(1, int(prefetch_workers))
        self.logmel = self._make_logmel()

    def _make_logmel(self):
        if self.sample_rate == 16000 and self.n_mels == 80 and self.win_length == 400 and self.hop_length == 160:
            return LogMel()
        from xsr.features import LogMelConfigurable

        fmax = 7600.0 if self.sample_rate == 16000 else float(self.sample_rate // 2)
        fmin = 20.0 if self.sample_rate == 16000 else 0.0
        return LogMelConfigurable(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            win_length=self.win_length,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            fmin=fmin,
            fmax=fmax,
            periodic_hann=self.periodic_hann,
        )

    def __iter__(self):
        if self.prefetch_workers <= 1:
            return _threaded_prefetch(self._iter_raw(worker_id=0, n_workers=1), maxsize=12)
        return _multiworker_prefetch(
            [self._iter_raw(worker_id=w, n_workers=self.prefetch_workers) for w in range(self.prefetch_workers)],
            maxsize=16,
        )

    def _iter_raw(self, worker_id: int = 0, n_workers: int = 1):
        epoch = 0
        local_logmel = self._make_logmel()
        while True:
            rng = np.random.default_rng(self.seed + epoch * 1009 + self.rank * 9173 + worker_id * 3571)
            order = rng.permutation(len(self.shards))
            # Partition shards across both distributed ranks AND local prefetch workers.
            global_workers = self.world_size * n_workers
            global_id = self.rank * n_workers + worker_id
            my_shards = [self.shards[i] for k, i in enumerate(order) if k % global_workers == global_id]
            if not my_shards:
                my_shards = [self.shards[int(i)] for i in order]
            buf_wavs: list[torch.Tensor] = []
            buf_mels: list[torch.Tensor] = []
            buf_prosody: list[torch.Tensor] = []
            for sp in my_shards:
                pf = pq.ParquetFile(sp)
                aud_col = "audio_flac" if "audio_flac" in pf.schema_arrow.names else "audio"
                id_col = "utt_id" if aud_col == "audio_flac" else "id"
                cols = [aud_col, id_col] if self.allowed_uids is not None else [aud_col]
                tbl = pf.read(columns=cols)
                auds = tbl.column(aud_col).to_pylist()
                allowed = (
                    [i for i, uid in enumerate(tbl.column(id_col).to_pylist()) if uid in self.allowed_uids]
                    if self.allowed_uids is not None else len(auds)
                )
                row_ord = rng.permutation(allowed)
                for idx in row_ord:
                    raw = auds[idx]["bytes"] if isinstance(auds[idx], dict) else auds[idx]
                    pcm, sr = sf.read(io.BytesIO(raw), dtype="int16")
                    if sr != self.sample_rate or pcm.ndim != 1 or len(pcm) < self.crop_samples:
                        continue
                    max_off = len(pcm) - self.crop_samples
                    off = int(rng.integers(0, max_off + 1)) if max_off > 0 else 0
                    cropped = pcm[off : off + self.crop_samples]
                    seg = pcm_to_float(cropped)
                    mel = local_logmel(seg)
                    if mel.shape[0] != self.total_frames:
                        continue
                    buf_wavs.append(seg)
                    buf_mels.append(mel)
                    if self.prosody_conditioning:
                        lf0, vuv, le, _ = extract_f0_energy(cropped, profile=self.profile)
                        buf_prosody.append(torch.from_numpy(np.stack((lf0, vuv, le), axis=-1)))
                    if len(buf_wavs) == self.batch_size:
                        batch = torch.stack(buf_wavs, dim=0), torch.stack(buf_mels, dim=0)
                        yield (*batch, torch.stack(buf_prosody)) if buf_prosody else batch
                        buf_prosody.clear()
                        buf_wavs.clear()
                        buf_mels.clear()
            epoch += 1


def _multiworker_prefetch(iterables: list, maxsize: int = 16):
    """Overlap multi-threaded FLAC/Parquet decoding with GPU compute for >95% GPU saturation."""
    q: queue.Queue = queue.Queue(maxsize=maxsize)
    stop_ev = threading.Event()
    errors: list[BaseException] = []

    def _worker(it) -> None:
        try:
            for item in it:
                while not stop_ev.is_set():
                    try:
                        q.put(item, timeout=0.5)
                        break
                    except queue.Full:
                        continue
                if stop_ev.is_set():
                    break
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
            stop_ev.set()

    threads = [
        threading.Thread(target=_worker, args=(it,), name=f"xsr-prefetch-{i}", daemon=True)
        for i, it in enumerate(iterables)
    ]
    for t in threads:
        t.start()
    try:
        while not stop_ev.is_set():
            try:
                yield q.get(timeout=0.5)
            except queue.Empty:
                if errors:
                    raise errors[0]
                if not any(t.is_alive() for t in threads):
                    break
        if errors:
            raise errors[0]
    finally:
        stop_ev.set()


def _threaded_prefetch(it, maxsize: int = 8):
    """Overlap HDD/NVMe parquet decoding with GPU compute in a bounded daemon thread (<50 MB RAM)."""
    q: queue.Queue = queue.Queue(maxsize=maxsize)
    sentinel = object()
    stop_ev = threading.Event()

    def _worker() -> None:
        try:
            for item in it:
                while not stop_ev.is_set():
                    try:
                        q.put(item, timeout=0.5)
                        break
                    except queue.Full:
                        continue
                if stop_ev.is_set():
                    break
        except BaseException as exc:  # noqa: BLE001
            q.put(exc)
        finally:
            try:
                q.put(sentinel, timeout=0.5)
            except queue.Full:
                pass

    t = threading.Thread(target=_worker, name="xsr-prefetch", daemon=True)
    t.start()
    try:
        while True:
            item = q.get()
            if item is sentinel:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop_ev.set()


class AcousticParquetStream:
    """Seeded duration-bucketed LibriSpeech + MFA + F0/energy stream for Stage 2/3 training."""

    def __init__(
        self,
        parquet_root: str,
        splits: list[str],
        mfa_path: str,
        speakers_json: str,
        f0_cache_path: str | None = None,
        batch_seconds: float = 120.0,
        max_batch_size: int = 24,
        max_seconds: float = 16.0,
        seed: int = 2026,
        rank: int = 0,
        world_size: int = 1,
        include_wav: bool = False,
        only_speaker_id: int | None = None,
        max_utts: int = 0,
        hard_uids_path: str = "",
        hard_mix_ratio: float = 0.20,
        prefetch_workers: int = 1,
        pin_memory: bool = False,
        profile: AudioProfile = LEGACY,
        punctuation_prosody: bool = False,
        allowed_uids: set[str] | None = None,
    ):
        self.shards: list[str] = []
        for s in splits:
            self.shards.extend(parquet_shards(parquet_root, s))
        if not self.shards:
            raise FileNotFoundError(f"no shards under {parquet_root} for {splits}")
        self.mfa = MfaPhoneStore(mfa_path)
        with open(speakers_json, encoding="utf-8") as fh:
            meta = json.load(fh)
        self.spk_to_idx: dict[int, int] = {int(k): int(v) for k, v in meta["id_to_idx"].items()}
        self.f0_cache = F0EnergyCache(f0_cache_path, profile) if (f0_cache_path and os.path.exists(f0_cache_path)) else None
        self.profile = profile
        self.punctuation_prosody = punctuation_prosody
        self.allowed_uids = allowed_uids
        self.batch_seconds = batch_seconds
        self.max_batch_size = max_batch_size
        self.max_seconds = max_seconds
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.include_wav = include_wav
        self.only_speaker_id = only_speaker_id
        self.max_utts = max_utts
        self.hard_uids_path = hard_uids_path
        self.hard_mix_ratio = float(hard_mix_ratio)
        self.prefetch_workers = max(1, int(prefetch_workers))
        self.pin_memory = bool(pin_memory)
        self._hard_uids: set[str] = set()
        self._hard_mtime: float = 0.0
        self._reload_hard_uids()
        self.logmel = make_logmel(profile)
        self._cached_d0: list[dict] | None = None

    def _reload_hard_uids(self) -> None:
        if not self.hard_uids_path or not os.path.exists(self.hard_uids_path):
            return
        try:
            mt = os.path.getmtime(self.hard_uids_path)
            if mt != self._hard_mtime:
                with open(self.hard_uids_path, encoding="utf-8") as fh:
                    self._hard_uids = set(json.load(fh).get("hard_uids", []))
                self._hard_mtime = mt
        except Exception:  # noqa: BLE001
            pass

    def _decode_row(self, uid: str, spk: int, raw: bytes, text: str = "") -> dict | None:
        if self.allowed_uids is not None and uid not in self.allowed_uids:
            return None
        if self.only_speaker_id is not None and spk != self.only_speaker_id:
            return None
        spk_idx = self.spk_to_idx.get(spk)
        if spk_idx is None:
            return None
        pcm, sr = sf.read(io.BytesIO(raw), dtype="int16")
        if sr != self.profile.sample_rate or pcm.ndim != 1:
            return None
        dur_s = len(pcm) / sr
        if dur_s < 0.5 or dur_s > self.max_seconds:
            return None
        n_fr = self.profile.num_frames(len(pcm))
        aligned = self.mfa.aligned_tokens_and_durations(
            uid, n_fr, profile=self.profile,
            punctuation_text=text if self.punctuation_prosody else None,
        )
        if aligned is None:
            return None
        phones, durs = aligned
        wav = pcm_to_float(pcm)
        mel = self.logmel(wav)
        if mel.shape[0] != n_fr:
            return None
        cached = self.f0_cache.get(uid) if self.f0_cache is not None else None
        if cached is not None and len(cached[0]) >= n_fr:
            lf0, vuv, le = cached[0][:n_fr], cached[1][:n_fr], cached[2][:n_fr]
        else:
            lf0, vuv, le, _ = extract_f0_energy(pcm, profile=self.profile)
        item = {
            "uid": uid,
            "text": text,
            "phones": phones,
            "durs": durs,
            "speaker_idx": spk_idx,
            "mel": mel,
            "log_f0": lf0,
            "vuv": vuv,
            "log_e": le,
        }
        if self.include_wav:
            item["wav"] = wav
        return item

    def _load_d0_items(self) -> list[dict]:
        if self._cached_d0 is not None:
            return self._cached_d0
        items: list[dict] = []
        for sp in self.shards:
            for uid, txt, spk, raw in acoustic_rows(sp):
                row = self._decode_row(uid, spk, raw, text=txt)
                if row is not None:
                    items.append(row)
                    if self.max_utts > 0 and len(items) >= self.max_utts:
                        self._cached_d0 = items
                        return items
        if not items:
            raise RuntimeError(f"no D0 utterances found for speaker_id={self.only_speaker_id}")
        self._cached_d0 = items
        return items

    def _yield_buckets(self, items: list[dict], rng: np.random.Generator):
        # Duration bucket with small seeded jitter (mirrors JSR data.py).
        items.sort(key=lambda x: x["mel"].shape[0] + float(rng.uniform(-15, 15)))
        batches: list[list[dict]] = []
        cur: list[dict] = []
        max_len = 0
        for it in items:
            t = it["mel"].shape[0]
            new_max = max(max_len, t)
            if cur and (
                len(cur) >= self.max_batch_size
                or (new_max * (len(cur) + 1)) / self.profile.frame_rate > self.batch_seconds
            ):
                batches.append(cur)
                cur = [it]
                max_len = t
            else:
                cur.append(it)
                max_len = new_max
        if cur:
            batches.append(cur)
        for bi in rng.permutation(len(batches)):
            yield collate_acoustic(batches[bi], include_wav=self.include_wav)

    def __iter__(self):
        if self.only_speaker_id is not None:
            return self._iter_raw(worker_idx=0, n_workers=1)
        if self.prefetch_workers <= 1:
            return _threaded_prefetch(
                self._iter_raw(worker_idx=0, n_workers=1, do_pin=self.pin_memory), maxsize=8
            )
        return self._iter_multiworker(self.prefetch_workers)

    def _iter_multiworker(self, n_workers: int):
        """Spawn `n_workers` concurrent daemon threads sharding Parquet/FLAC/LogMel decoding!"""
        q: queue.Queue = queue.Queue(maxsize=max(12, n_workers * 3))
        stop_ev = threading.Event()
        err_box: list[BaseException] = []

        def _worker(w_idx: int) -> None:
            try:
                for batch in self._iter_raw(
                    worker_idx=w_idx, n_workers=n_workers, do_pin=self.pin_memory, stop_ev=stop_ev
                ):
                    if stop_ev.is_set():
                        return
                    while not stop_ev.is_set():
                        try:
                            q.put(batch, timeout=0.2)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:  # noqa: BLE001
                err_box.append(exc)
                stop_ev.set()

        threads = [
            threading.Thread(target=_worker, args=(i,), daemon=True, name=f"xsr-prefetch-{i}")
            for i in range(n_workers)
        ]
        for t in threads:
            t.start()
        try:
            while True:
                if err_box:
                    raise err_box[0]
                try:
                    yield q.get(timeout=0.5)
                except queue.Empty:
                    if err_box:
                        raise err_box[0]
                    continue
        finally:
            stop_ev.set()
            for t in threads:
                t.join(timeout=2.0)

    def _iter_raw(
        self,
        worker_idx: int = 0,
        n_workers: int = 1,
        do_pin: bool = False,
        stop_ev: threading.Event | None = None,
    ):
        epoch = 0
        if self.only_speaker_id is not None:
            items = self._load_d0_items()
            while True:
                rng = np.random.default_rng(self.seed + epoch * 1009)
                yield from self._yield_buckets(list(items), rng)
                epoch += 1
        eff_rank = self.rank * n_workers + worker_idx
        eff_world = max(1, self.world_size * n_workers)
        while True:
            rng = np.random.default_rng(self.seed + epoch * 1009 + eff_rank * 9173)
            order = rng.permutation(len(self.shards))
            my_shards = [self.shards[i] for k, i in enumerate(order) if k % eff_world == eff_rank]
            if not my_shards:
                my_shards = [self.shards[int(order[eff_rank % len(order)])]]
            window: list[dict] = []
            for sp in my_shards:
                self._reload_hard_uids()
                for uid, txt, spk, raw in acoustic_rows(sp):
                    if stop_ev is not None and stop_ev.is_set():
                        return
                    row = self._decode_row(uid, spk, raw, text=txt)
                    if row is not None:
                        window.append(row)
                        # Active closed-loop hard-example curriculum: upsample JSR-misrecognized utts 3x!
                        if self._hard_uids and uid in self._hard_uids and self.hard_mix_ratio > 0:
                            window.append(row)
                            window.append(row)
                        if len(window) >= 192:
                            for b in self._yield_buckets(window, rng):
                                yield b.pin_memory() if do_pin else b
                            window.clear()
            if window:
                for b in self._yield_buckets(window, rng):
                    yield b.pin_memory() if do_pin else b
            epoch += 1
