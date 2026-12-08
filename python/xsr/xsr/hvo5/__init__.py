"""XSR v5.0.0 Differentiable Production & Waveform-Physics Objective Suite (`hvo5`).

Modules:
  - `clock.py`: Exact O(N) shift-invariant cyclostationary clock-texture loss (hop=480).
  - `transport.py`: 2 ms smooth 1D Wasserstein-1 consonant temporal transport, signed level & inter-band lag.
  - `frication.py`: Speckle-invariant multi-pool log-ERB aperiodic loss & two-draw squared cross-seed diversity.
  - `production_loss.py`: Curated 8-family HPL/PML-v5 + Lagged Joint Dynamics + Anti-Goodhart PCGrad controller.
  - `tract.py`: FP32 differentiable liftered formant cepstrum & velopharyngeal nasalization flux (`A1-P0`/`A1-P1`).
  - `fixtures.py`: 10 mandatory pre-training corruption & invariance self-tests.
"""
from .clock import CyclostationaryClockLoss, clock_texture_score_torch
from .frication import SpeckleInvariantAperiodicLoss, two_draw_diversity_loss
from .production_loss import (
    HplV5ProductionLoss,
    TrustDecayController,
    huber_linear_tail,
    pcgrad_project_single_anchor,
)
from .tract import VocalTractNasalFormantLoss
from .transport import ConsonantTemporalTransportLoss

__all__ = [
    "CyclostationaryClockLoss",
    "clock_texture_score_torch",
    "ConsonantTemporalTransportLoss",
    "SpeckleInvariantAperiodicLoss",
    "two_draw_diversity_loss",
    "VocalTractNasalFormantLoss",
    "HplV5ProductionLoss",
    "TrustDecayController",
    "huber_linear_tail",
    "pcgrad_project_single_anchor",
]
