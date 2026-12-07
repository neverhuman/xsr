"""Training-only losses for the acoustic naturalness ablations."""
import math

import torch
import torch.nn.functional as F

from xsr.audio_profile import LEGACY
from xsr.features import F_MAX, F_MIN


def ripple_bin_start(profile):
    if profile == LEGACY:
        lo, hi = F_MIN, F_MAX
    else:
        lo = 20.0 if profile.hop_samples in (240, 480) else 0.0
        hi = profile.sample_rate / 2
    m0, m1 = math.log1p(lo / 700), math.log1p(hi / 700)
    centers = [
        700 * math.expm1(m0 + (m1 - m0) * (i + 1) / (profile.n_mels + 1))
        for i in range(profile.n_mels)
    ]
    return max(0, min(range(profile.n_mels), key=lambda i: abs(centers[i] - 1708)) - 1)


def formant_contrast_shortfall(predicted, target, voiced, bin_lo: int = 8, bin_hi: int = 72):
    """Prevent acoustic mel flattening in vocal-tract formant bands (300-4000 Hz, F6)."""
    p_band = predicted[..., bin_lo:bin_hi]
    t_band = target.detach()[..., bin_lo:bin_hi]
    p_std = p_band.std(dim=-1)
    t_std = t_band.std(dim=-1)
    shortfall = F.relu(t_std - p_std)
    counts = voiced.sum(dim=1).clamp_min(1)
    per_clip = (shortfall.square() * voiced).sum(dim=1) / counts
    eligible = voiced.sum(dim=1) >= 6
    return (per_clip * eligible).sum() / eligible.sum().clamp_min(1)


def high_mel_ripple_shortfall(predicted, target, voiced, bin_start):
    """Pull voiced high-band curvature toward the reference where it is too weak."""
    p = predicted.diff(n=2, dim=-1)[..., bin_start:]
    t = target.detach().diff(n=2, dim=-1)[..., bin_start:]
    residual = torch.where(p.abs() < t.abs(), p - t, 0)
    counts = voiced.sum(dim=1)
    eligible = counts >= 6
    per_clip = (residual.square().mean(dim=-1) * voiced).sum(dim=1) / counts.clamp_min(1)
    return (per_clip * eligible).sum() / eligible.sum().clamp_min(1)


def prosody_naturalness_loss(predicted_f0, predicted_energy, voicing_logits, batch, valid):
    """Train the voiced pitch contour and placement of quiet internal pauses."""
    voiced = valid & (batch.vuv > 0.5)
    count = voiced.sum(dim=1, keepdim=True).clamp_min(1)
    reference_f0 = batch.log_f0.float()
    pred_mean = (predicted_f0 * voiced).sum(dim=1, keepdim=True) / count
    ref_mean = (reference_f0 * voiced).sum(dim=1, keepdim=True) / count
    pred_centered = (predicted_f0 - pred_mean) * voiced
    ref_centered = (reference_f0 - ref_mean) * voiced
    pred_std = (pred_centered.square().sum(dim=1, keepdim=True) / count + 1e-8).sqrt()
    ref_std = (ref_centered.square().sum(dim=1, keepdim=True) / count + 1e-8).sqrt()
    eligible = count >= 8
    contour = (pred_centered - ref_centered).abs().sum(dim=1, keepdim=True) / count
    pitch = ((contour + F.relu(ref_std - pred_std).square()) * eligible).sum() / eligible.sum().clamp_min(1)

    energy = batch.log_e.float()
    threshold = (energy * voiced).sum(dim=1, keepdim=True) / count - 1
    # Edges outside the first and last voiced frames have no internal pause target.
    internal = valid & (voiced.cumsum(1) > 0) & (voiced.flip((1,)).cumsum(1).flip((1,)) > 0)
    quiet = (~voiced & (energy < threshold) & internal).float()
    soft_pause = torch.sigmoid(-voicing_logits) * torch.sigmoid(4 * (threshold - predicted_energy))
    pause = ((soft_pause - quiet).abs() * internal).sum() / internal.sum().clamp_min(1)
    return pitch + 0.5 * pause
