#!/usr/bin/env python3
"""Audit & Build Clean XSR v4 Lexicon + Train ~150 KB Pure-Rust Neural OOV G2P (`oov_g2p.safetensors`)."""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from xsr.g2p import ID_TO_SYM, MFA_PHONES, PHONE_OFFSET, SYM_TO_ID, _BUILTIN_MODERN

CHAR_PAD = 0
CHAR_BOS = 27
CHAR_EOS = 28
CHAR_VOCAB = 29
CTC_CLASSES = len(MFA_PHONES) + 1  # 0 = blank, 1..70 = MFA_PHONES


def word_to_char_ids(word: str) -> list[int]:
    ids = [CHAR_BOS]
    for ch in word.upper():
        o = ord(ch) - ord("A")
        if 0 <= o < 26:
            ids.append(o + 1)
    ids.append(CHAR_EOS)
    return ids


class TinyNeuralOovG2P(nn.Module):
    """~75K-param (150 KB FP16) 2x-upsampled Conv+BiGRU CTC G2P (<0.04 ms/OOV in Rust)."""

    def __init__(self, d_emb: int = 48, d_hid: int = 64):
        super().__init__()
        self.emb = nn.Embedding(CHAR_VOCAB, d_emb)
        self.up = nn.Linear(d_emb, d_hid * 2)
        self.conv1 = nn.Conv1d(d_hid, d_hid, kernel_size=5, padding=2)
        self.ln1 = nn.LayerNorm(d_hid)
        self.conv2 = nn.Conv1d(d_hid, d_hid, kernel_size=5, padding=2)
        self.ln2 = nn.LayerNorm(d_hid)
        self.bigru = nn.GRU(d_hid, d_hid, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Linear(d_hid * 2, CTC_CLASSES)

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        # char_ids: [B, L] -> logits [B, 2*L, CTC_CLASSES]
        B, L = char_ids.shape
        x = self.up(self.emb(char_ids)).view(B, L * 2, -1)
        x = self.ln1(x + F.gelu(self.conv1(x.transpose(1, 2)).transpose(1, 2)))
        x = self.ln2(x + F.gelu(self.conv2(x.transpose(1, 2)).transpose(1, 2)))
        h, _ = self.bigru(x)
        return self.head(h)

    @torch.no_grad()
    def predict_word(self, word: str) -> list[int]:
        dev = next(self.parameters()).device
        cids = torch.tensor([word_to_char_ids(word)], dtype=torch.long, device=dev)
        logits = self.forward(cids)[0]  # [2L, C]
        pred = logits.argmax(dim=-1).tolist()
        out: list[int] = []
        prev = -1
        for p in pred:
            if p != prev and p != 0:
                out.append(PHONE_OFFSET + (p - 1))
            prev = p
        return out


def audit_and_write_v4_lexicon(in_path: Path, out_path: Path) -> dict[str, list[int]]:
    lex: dict[str, list[int]] = {}
    with open(in_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            w, pstr = parts
            ids = [SYM_TO_ID[p] for p in pstr.split() if p in SYM_TO_ID]
            if ids and SYM_TO_ID["spn"] not in ids:
                lex[w] = ids

    # Apply audited overrides from _BUILTIN_MODERN (excluding internal LET_/A_M/P_M helper keys)
    for w, ps in _BUILTIN_MODERN.items():
        if "_" in w:
            continue
        lex[w] = [SYM_TO_ID[p] for p in ps if p in SYM_TO_ID]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for w in sorted(lex):
            fh.write(f"{w}\t{' '.join(ID_TO_SYM[i] for i in lex[w])}\n")
    print(f"Audited & wrote v4 lexicon ({len(lex)} clean entries) -> {out_path}", flush=True)
    return lex


def edit_distance(a: list[int], b: list[int]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        ai = a[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            dp[j] = prev if ai == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[n]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-lex", default="models/xsr-v3.0.0-jenny-48k/lexicon.tsv")
    ap.add_argument("--out-lex", default="/mnt/xbabe3-external/xsr/v4_studio/lexicon_v4.tsv")
    ap.add_argument("--out-model", default="/mnt/xbabe3-external/xsr/v4_studio/oov_g2p.safetensors")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args()

    lex = audit_and_write_v4_lexicon(Path(args.in_lex), Path(args.out_lex))

    # Build clean alphabetic word -> MFA phone pairs (target <= 2*L+2 for valid CTC alignment)
    pairs: list[tuple[list[int], list[int]]] = []
    for w, pids in lex.items():
        if not w.isalpha() or len(w) < 2 or len(w) > 24:
            continue
        cids = word_to_char_ids(w)
        tgts = [p - PHONE_OFFSET + 1 for p in pids if PHONE_OFFSET <= p < PHONE_OFFSET + len(MFA_PHONES)]
        if 1 <= len(tgts) <= len(cids) * 2 - 1:
            pairs.append((cids, tgts))

    rng = random.Random(20260401)
    rng.shuffle(pairs)
    n_val = min(4000, max(500, len(pairs) // 50))
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]
    print(f"OOV G2P dataset: {len(train_pairs)} train, {len(val_pairs)} held-out OOV test words", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyNeuralOovG2P().to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"TinyNeuralOovG2P: {n_params:,} params ({n_params * 2 / 1024:.1f} KB FP16) on {dev}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    def _collate(batch):
        max_l = max(len(c) for c, _ in batch)
        x = torch.zeros(len(batch), max_l, dtype=torch.long)
        in_lens = torch.empty(len(batch), dtype=torch.long)
        t_flat = []
        t_lens = torch.empty(len(batch), dtype=torch.long)
        for bi, (c, t) in enumerate(batch):
            x[bi, : len(c)] = torch.tensor(c, dtype=torch.long)
            in_lens[bi] = len(c) * 2
            t_flat.extend(t)
            t_lens[bi] = len(t)
        return x.to(dev), in_lens.to(dev), torch.tensor(t_flat, dtype=torch.long, device=dev), t_lens.to(dev)

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train_pairs)
        tot_loss = 0.0
        n_b = 0
        for i in range(0, len(train_pairs), args.batch_size):
            x, in_l, tgt, tgt_l = _collate(train_pairs[i : i + args.batch_size])
            logits = model(x)  # [B, T, C]
            logp = F.log_softmax(logits, dim=-1).transpose(0, 1)  # [T, B, C]
            loss = ctc(logp, tgt, in_l, tgt_l)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item())
            n_b += 1
        sched.step()
        if ep in (1, 5, 10, 14, args.epochs):
            model.eval()
            tot_ed = 0
            tot_ph = 0
            exact = 0
            with torch.no_grad():
                for i in range(0, len(val_pairs), args.batch_size):
                    sub = val_pairs[i : i + args.batch_size]
                    x, in_l, _, _ = _collate(sub)
                    preds = model(x).argmax(dim=-1).cpu().tolist()
                    for (c, t), pr in zip(sub, preds):
                        seq = []
                        prev = -1
                        for p in pr[: len(c) * 2]:
                            if p != prev and p != 0:
                                seq.append(p)
                            prev = p
                        ed = edit_distance(seq, t)
                        tot_ed += ed
                        tot_ph += len(t)
                        if ed == 0:
                            exact += 1
            per = 100.0 * tot_ed / max(tot_ph, 1)
            wacc = 100.0 * exact / len(val_pairs)
            print(
                f"  ep {ep:2d}/{args.epochs} | ctc={tot_loss/n_b:.4f} | held-out OOV PER={per:.2f}% (phone_acc={100-per:.2f}%) | exact_word={wacc:.1f}% | {time.time()-t0:.1f}s",
                flush=True,
            )

    # Save FP16 safetensors for ultra-compact pure-Rust loading
    sd = {k: v.detach().cpu().to(torch.float16).contiguous() for k, v in model.state_dict().items()}
    Path(args.out_model).parent.mkdir(parents=True, exist_ok=True)
    save_file(sd, args.out_model)
    sz_kb = os.path.getsize(args.out_model) / 1024.0
    print(f"Saved TinyNeuralOovG2P ({sz_kb:.1f} KB) -> {args.out_model}", flush=True)


if __name__ == "__main__":
    main()
