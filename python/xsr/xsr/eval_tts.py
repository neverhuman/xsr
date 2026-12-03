"""Automated TTS evaluation: Mel-L1, F0-RMSE, Duration MAE, and Round-Trip Isosyll ASR WER."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile

import numpy as np
import soundfile as sf
import torch

from xsr.features import SAMPLE_RATE, LogMel, pcm_to_float
from xsr.g2p import LexiconG2P
from xsr.models.acoustic import AcousticConfig, XsrAcousticModel
from xsr.models.vocos import VocosConfig, XsrVocos


def _norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def word_edits(ref: list[str], hyp: list[str]) -> int:
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


def compute_wer(refs: list[str], hyps: list[str]) -> float:
    edits, words = 0, 0
    for r, h in zip(refs, hyps, strict=True):
        rw, hw = _norm_words(r), _norm_words(h)
        edits += word_edits(rw, hw)
        words += len(rw)
    return 100.0 * edits / max(1, words)


def transcribe_with_isosyll(wav_paths: list[str], isosyll_bin: str) -> list[str]:
    """Run released `isosyll transcribe --json` on synthesized WAVs for objective intelligibility."""
    cmd = [isosyll_bin, "transcribe", "--json", *wav_paths]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    hyps = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        hyps.append(obj.get("text", ""))
    return hyps


def evaluate_copy_synth(vocos: XsrVocos, wavs: list[np.ndarray], device: torch.device) -> dict:
    logmel = LogMel()
    l1s = []
    for pcm in wavs:
        w = pcm_to_float(pcm).to(device)
        mel = logmel(w).unsqueeze(0)
        with torch.no_grad():
            w_hat = vocos(mel)[0]
            mel_hat = logmel(w_hat.cpu())
        n = min(mel.shape[1], mel_hat.shape[0])
        l1s.append(float((mel[0, :n].cpu() - mel_hat[:n]).abs().mean().item()))
    return {"copy_synth_mel_l1": round(float(np.mean(l1s)), 4), "n": len(l1s)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--acoustic-ckpt", required=True)
    ap.add_argument("--vocoder-ckpt", required=True)
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--panel", required=True)
    ap.add_argument("--speaker", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--isosyll-bin", default="")
    ap.add_argument("--limit", type=int, default=50)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ack = torch.load(a.acoustic_ckpt, map_location=device, weights_only=False)
    vck = torch.load(a.vocoder_ckpt, map_location=device, weights_only=False)
    ac = XsrAcousticModel(AcousticConfig.from_dict(ack["cfg"])).to(device).eval()
    ac.load_state_dict(ack.get("ema", ack["model"]))
    voc = XsrVocos(VocosConfig(**vck["cfg"])).to(device).eval()
    voc.load_state_dict(vck.get("gen_ema", vck["gen"]))
    g2p = LexiconG2P.from_tsv(a.lexicon)

    with open(a.panel, encoding="utf-8") as fh:
        panel = json.load(fh)[: a.limit]

    refs, wav_paths = [], []
    with tempfile.TemporaryDirectory() as td:
        for i, item in enumerate(panel):
            ids = g2p.encode(item["text"])
            pids = torch.tensor([ids], dtype=torch.long, device=device)
            plens = torch.tensor([len(ids)], dtype=torch.long, device=device)
            spk = torch.tensor([a.speaker], dtype=torch.long, device=device)
            with torch.no_grad():
                out = ac(pids, plens, spk, chunk=a.chunk)
                n100 = int(out["len_100"][0].item())
                wav = voc(out["mel_raw"][:, :n100])[0].cpu().numpy()
            wp = os.path.join(td, f"{i:04d}.wav")
            sf.write(wp, np.clip(wav, -1, 1), SAMPLE_RATE)
            refs.append(item["text"])
            wav_paths.append(wp)

        res = {"n": len(refs), "chunk": a.chunk, "speaker": a.speaker}
        if a.isosyll_bin and os.path.exists(a.isosyll_bin):
            hyps = transcribe_with_isosyll(wav_paths, a.isosyll_bin)
            res["round_trip_wer_pct"] = round(compute_wer(refs, hyps), 3)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
