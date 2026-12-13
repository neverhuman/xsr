#!/usr/bin/env python3
"""Rebuild the XSR v6.2.0 Kestrel vocoder: v6.1's vocoder re-gridded onto a sub-hop preset, with no training.

v6.2.0 ships v6.1's network unchanged except for the vocoder's synthesis grid: `NSF_VOCOS_48K_V6_2_KESTREL_W1440`
(30 ms window, two 5 ms sub-hops per 10 ms frame) instead of v6.1's W1920 / 10 ms hop. The weights come from
`warmstart_vocos_v6_from_v5` applied to v6.1's `vocoder_ema`: harmonic filter rows interpolated to the new bin grid,
the head's 96 ERB noise rows remapped from the hybrid to the smooth ERB band layout the sub-hop vocoder uses
(no step-0 noise offset for W960/W1440, PR #85), sub-hop heads identical. `room_floor_log` has the same shape and is
copied by index, not remapped.

The run is CPU-only and deterministic, so anyone can rebuild the shipped `vocos.int8.safetensors` byte for byte:

    python3 scripts/warmstart_v62_vocoder.py \
        --source wise_a05_kestrel_lead.pt --out w1440_v620.pt
    python3 scripts/export_v6_safetensors.py --arch v5 --bundle-schema xsr.bundle/v5 \
        --acoustic-ckpt wise_a05_kestrel_lead.pt --vocoder-ckpt w1440_v620.pt --weights ema --allow-custom-preset \
        --lexicon models/xsr-v6.1.0-jenny-48k/lexicon.tsv --oov-g2p models/xsr-v6.1.0-jenny-48k/oov_g2p.safetensors \
        --out-root exports --name xsr_v6_2_0_int8 --xsr-bin target/release/xsr

`benchmarks/v6/release/v6.2.0/selection_decision.json` records the expected SHA-256 of every input and output.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from xsr.models.vocos import VOCOS_PRESETS, XsrVocos, warmstart_vocos_v6_from_v5  # noqa: E402

V61_SOURCE_SHA256 = "80822cd4e25feac7d96fa388ab796d50dbafdf207365b399d3af922a5cfb9a66"  # wise_a05_kestrel_lead.pt
SEED = 20260662  # unused when every tensor is warm-started (checked below); fixed for the record


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="v6.1.0 source checkpoint (wise_a05_kestrel_lead.pt)")
    ap.add_argument("--out", required=True, help="Output vocoder checkpoint for export_v6_safetensors.py")
    ap.add_argument("--preset", default="NSF_VOCOS_48K_V6_2_KESTREL_W1440", choices=sorted(VOCOS_PRESETS))
    ap.add_argument("--allow-other-source", action="store_true", help="Skip the v6.1.0 source SHA-256 check")
    a = ap.parse_args()

    src = Path(a.source)
    src_sha = _sha256(src)
    if src_sha != V61_SOURCE_SHA256 and not a.allow_other_source:
        print(f"error: {src} sha256 {src_sha} is not the v6.1.0 source {V61_SOURCE_SHA256}", file=sys.stderr)
        return 2
    ck = torch.load(src, map_location="cpu", weights_only=False)
    if not isinstance(ck.get("vocoder_ema"), dict):
        print(f"error: {src} has no `vocoder_ema` state dict", file=sys.stderr)
        return 2

    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    cfg = VOCOS_PRESETS[a.preset]
    voc = XsrVocos(cfg)
    stats = warmstart_vocos_v6_from_v5(voc, ck["vocoder_ema"])
    if int(stats.get("fresh", 0)) != 0:
        print(f"error: warm-start left {stats['fresh']} tensors at random init: {stats}", file=sys.stderr)
        return 3
    sd = {k: v.detach().clone() for k, v in voc.state_dict().items()}
    out = Path(a.out)
    torch.save(
        {
            "model": sd,
            "ema": sd,
            "vocoder_cfg": cfg.to_dict(),
            "preset": a.preset,
            "arch": "v5",
            "step": 0,
            "warmstart": {"source_sha256": src_sha, "source_key": "vocoder_ema", "stats": stats, "device": "cpu"},
        },
        out,
    )
    print(f"{out}: {a.preset} warm-started from {src.name} ({stats}); sha256 {_sha256(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
