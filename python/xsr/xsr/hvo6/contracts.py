"""hvo6 contracts: shared data types and gradient-safe math primitives (`hvo6/contracts.py`).

Everything in ``xsr.hvo6`` is training-side only.  Conventions:

* waveforms are ``[B, T]`` at 48 kHz in ``[-1, 1]``;
* masks are soft frame weights in ``[0, 1]`` computed from the reference (or the plan, or a
  detached render) and treated as constants -- gradients flow through feature *values*, never
  through segmentation decisions;
* all spectral math runs in FP32 (FP16/BF16 inputs are promoted, autocast is disabled) and is
  FP64-compatible so finite-difference gradient checks can run in double precision.

Fixes of the v6 reference implementation that live here:

* power spectra are ``X.real**2 + X.imag**2`` (``X.abs()**2`` has a NaN gradient at ``|X| = 0``);
* ``safe_atan2`` returns a zero gradient at the origin instead of ``0 * NaN``;
* every timestamped feature carries a :class:`FeatureTrack` so the 21.333 ms ``center=False``
  analysis offset can never be silently mixed with centred frames again.
"""
from __future__ import annotations

import contextlib
import enum
import math
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Optional, Sequence

import torch

SR = 48_000

#: The eight production mechanism families (shared with ``controller.py`` / ``production_loss.py``).
FAMILY_IDS: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8")

FAMILY_NAMES: dict[str, str] = {
    "F1": "pitch-synchronous harmonic source & glottal physics",
    "F2": "stochastic frication / aspiration / air band",
    "F3": "per-event consonant transport",
    "F4": "vocal tract envelope, transitions, velopharyngeal port",
    "F5": "physiological production coupling",
    "F6": "guarded circular phase",
    "F7": "breath & respiratory state",
    "F8": "cyclostationary clock excess & rate invariance",
}


# --------------------------------------------------------------------------------------------------
# Enumerations
# --------------------------------------------------------------------------------------------------
class Route(str, enum.Enum):
    """Training route.  Values match ``production_loss.Route`` (``"A"`` .. ``"D"``)."""

    ROUTE_A = "A"  # sample/event aligned (teacher forced)
    ROUTE_B = "B"  # free-run, same text / distributional
    ROUTE_C = "C"  # streaming / paragraph
    ROUTE_D = "D"  # two-draw stochastic texture


class PairingType(str, enum.Enum):
    """How a model render relates to the reference it is compared with."""

    SAMPLE_ALIGNED = "sample_aligned"
    EVENT_ALIGNED = "event_aligned"
    SAME_TEXT_UNALIGNED = "same_text_unaligned"
    CONTEXT_MATCHED_UNPAIRED = "context_matched_unpaired"
    SAME_PLAN_DIFFERENT_TEXTURE_SEED = "same_plan_different_texture_seed"
    SAME_SEED_DIFFERENT_STREAM_SCHEDULE = "same_seed_different_stream_schedule"

    @property
    def is_aligned(self) -> bool:
        return self in (PairingType.SAMPLE_ALIGNED, PairingType.EVENT_ALIGNED)

    @property
    def hpl_pairing(self) -> str:
        """Equivalent ``production_loss.PairingType`` value (zero-glue Lane 2 integration)."""
        return _HPL_PAIRING[self]

    @property
    def default_route(self) -> Route:
        return _DEFAULT_ROUTE[self]


_HPL_PAIRING = {
    PairingType.SAMPLE_ALIGNED: "aligned",
    PairingType.EVENT_ALIGNED: "aligned",
    PairingType.SAME_TEXT_UNALIGNED: "free_run",
    PairingType.CONTEXT_MATCHED_UNPAIRED: "distributional",
    PairingType.SAME_PLAN_DIFFERENT_TEXTURE_SEED: "two_draw",
    PairingType.SAME_SEED_DIFFERENT_STREAM_SCHEDULE: "streaming",
}
_DEFAULT_ROUTE = {
    PairingType.SAMPLE_ALIGNED: Route.ROUTE_A,
    PairingType.EVENT_ALIGNED: Route.ROUTE_A,
    PairingType.SAME_TEXT_UNALIGNED: Route.ROUTE_B,
    PairingType.CONTEXT_MATCHED_UNPAIRED: Route.ROUTE_B,
    PairingType.SAME_PLAN_DIFFERENT_TEXTURE_SEED: Route.ROUTE_D,
    PairingType.SAME_SEED_DIFFERENT_STREAM_SCHEDULE: Route.ROUTE_C,
}


# --------------------------------------------------------------------------------------------------
# Data contracts
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FeatureTrack:
    """A frame-synchronous feature with exact timestamps.

    ``values`` is ``[B, C, N]`` (or ``[B, N]``); frame ``n`` is centred at
    ``first_center_s + n * hop_s`` seconds from the start of the waveform, and its analysis
    support spans ``[centre - left_support_s, centre + right_support_s]``.
    """

    values: torch.Tensor
    sample_rate: int
    first_center_s: float
    hop_s: float
    left_support_s: float
    right_support_s: float
    valid_mask: Optional[torch.Tensor] = None
    channel_names: tuple[str, ...] = ()
    units: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.hop_s <= 0:
            raise ValueError("hop_s must be positive")
        if self.left_support_s < 0 or self.right_support_s < 0:
            raise ValueError("support must be non-negative")
        if self.valid_mask is not None and self.valid_mask.shape[-1] != self.values.shape[-1]:
            raise ValueError("valid_mask must share the frame axis of values")
        if self.channel_names and self.values.dim() == 3 and len(self.channel_names) != self.values.shape[1]:
            raise ValueError("channel_names must match the channel axis")

    @property
    def n_frames(self) -> int:
        return int(self.values.shape[-1])

    @property
    def frame_rate(self) -> float:
        return 1.0 / self.hop_s

    def times(self) -> torch.Tensor:
        """Frame centre times in seconds, ``[N]``."""
        n = torch.arange(self.n_frames, dtype=torch.float64)
        out_dtype = self.values.dtype if self.values.is_floating_point() else torch.float32
        return (self.first_center_s + n * self.hop_s).to(device=self.values.device, dtype=out_dtype)

    def center_sample(self, n: int) -> float:
        return (self.first_center_s + n * self.hop_s) * self.sample_rate

    def with_values(self, values: torch.Tensor, **kw: Any) -> "FeatureTrack":
        d = dict(values=values, sample_rate=self.sample_rate, first_center_s=self.first_center_s,
                 hop_s=self.hop_s, left_support_s=self.left_support_s, right_support_s=self.right_support_s,
                 valid_mask=self.valid_mask, channel_names=self.channel_names, units=self.units)
        d.update(kw)
        return FeatureTrack(**d)

    def aligned_with(self, other: "FeatureTrack", tol_s: float = 1e-7) -> bool:
        return (abs(self.first_center_s - other.first_center_s) <= tol_s and abs(self.hop_s - other.hop_s) <= tol_s
                and self.n_frames == other.n_frames)


@dataclass(frozen=True)
class SynthesisTrainingResult:
    """Everything a generator step hands to the objective."""

    waveform: torch.Tensor                      # [B, T]
    waveform_lengths: torch.Tensor              # [B] valid samples per row
    source_aux: Mapping[str, Any] = field(default_factory=dict)
    acoustic_aux: Mapping[str, Any] = field(default_factory=dict)
    route_id: Route = Route.ROUTE_A
    texture_seed: Optional[int] = None
    prosody_seed: Optional[int] = None
    sample_origin_s: float = 0.0
    pairing: PairingType = PairingType.SAMPLE_ALIGNED

    def __post_init__(self) -> None:
        if self.waveform.dim() != 2:
            raise ValueError("waveform must be [B, T]")
        if self.waveform_lengths.shape[0] != self.waveform.shape[0]:
            raise ValueError("waveform_lengths must be [B]")

    def valid_sample_mask(self) -> torch.Tensor:
        t = torch.arange(self.waveform.shape[-1], device=self.waveform.device)
        return (t[None] < self.waveform_lengths.to(t.device)[:, None]).to(self.waveform.dtype)


@dataclass(frozen=True)
class LossLedgerEntry:
    """One logged (detached) loss scalar."""

    name: str
    family: str
    value: float
    route: Route
    pairing: PairingType
    valid_event_count: int = 1
    weight: float = 1.0
    finite: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class LossPiece:
    """One differentiable loss scalar emitted by a family.

    Duck-type compatible with ``production_loss.LossPiece.from_any`` (``owner``, ``scalar``,
    ``pairing_type``, ``draws`` are exposed as properties), so no glue is needed.
    """

    name: str
    family: str
    loss: torch.Tensor
    route: Route
    pairing: PairingType
    valid_event_count: int = 1
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.family not in FAMILY_IDS and not str(self.family).startswith("core:"):
            raise ValueError(f"unknown family {self.family!r}")

    # -- production_loss.LossPiece duck typing --------------------------------------------------
    @property
    def owner(self) -> str:
        return self.family

    @property
    def scalar(self) -> torch.Tensor:
        return self.loss.reshape(())

    @property
    def pairing_type(self) -> str:
        return self.pairing.hpl_pairing if isinstance(self.pairing, PairingType) else str(self.pairing)

    @property
    def draws(self) -> tuple[str, ...]:
        return ("A", "B") if Route(self.route) is Route.ROUTE_D else ("A",)

    @property
    def requires_alignment(self) -> bool:
        return isinstance(self.pairing, PairingType) and self.pairing is PairingType.SAMPLE_ALIGNED

    def get(self, key: str, default: Any = None) -> Any:  # pragma: no cover - mapping-like access
        return getattr(self, key, self.metadata.get(key, default))

    def ledger_entry(self, weight: float = 1.0) -> LossLedgerEntry:
        v = float(self.loss.detach().reshape(()).item())
        return LossLedgerEntry(self.name, self.family, v, Route(self.route), PairingType(self.pairing),
                               int(self.valid_event_count), weight, math.isfinite(v), dict(self.metadata))


# --------------------------------------------------------------------------------------------------
# Precision helpers
# --------------------------------------------------------------------------------------------------
def as_fp(x: torch.Tensor) -> torch.Tensor:
    """Promote half / bfloat16 to FP32; keep FP32 / FP64 as they are."""
    if x.dtype in (torch.float16, torch.bfloat16) or not x.is_floating_point():
        return x.float()
    return x


@contextlib.contextmanager
def fp32_region(device_type: str = "cpu") -> Iterator[None]:
    """Disable autocast for the enclosed region (CUDA, MPS and CPU)."""
    try:
        ctx = torch.autocast(device_type=device_type, enabled=False)
    except Exception:  # pragma: no cover - device without autocast support
        ctx = contextlib.nullcontext()
    with ctx:
        yield


def zero_like_graph(x: torch.Tensor) -> torch.Tensor:
    """A scalar zero that stays connected to ``x``'s graph (so ``backward`` never fails)."""
    return (x * 0.0).sum()


def wmean(v: torch.Tensor, w: Optional[torch.Tensor] = None, dim: int | Sequence[int] = -1) -> torch.Tensor:
    """Weighted mean; returns 0 (not NaN) when all weights are zero."""
    if w is None:
        return v.mean(dim)
    w = w.to(v.dtype)
    return (v * w).sum(dim) / w.expand_as(v).sum(dim).clamp_min(1e-6)


# --------------------------------------------------------------------------------------------------
# Smooth / gradient-safe primitives
# --------------------------------------------------------------------------------------------------
def pseudo_huber(e: torch.Tensor, delta: float | torch.Tensor = 1.0) -> torch.Tensor:
    """``delta^2 (sqrt(1 + (e/delta)^2) - 1)``: smooth everywhere, zero value and gradient at 0."""
    d = torch.as_tensor(delta, dtype=e.dtype, device=e.device)
    return d * d * (torch.sqrt(1.0 + (e / d) ** 2) - 1.0)


def smooth_abs(e: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """``sqrt(e^2 + eps^2) - eps`` (C-infinity |e|, zero at 0)."""
    return torch.sqrt(e * e + eps * eps) - eps


def deadzone_huber(z: torch.Tensor, delta: float | torch.Tensor = 0.0, knee: float = 1.0) -> torch.Tensor:
    """Huber penalty that is exactly zero for ``|z| <= delta`` (C1 at the dead-zone edge)."""
    a = (z.abs() - delta).clamp_min(0.0)
    return torch.where(a < knee, 0.5 * a * a / knee, a - 0.5 * knee)


def one_sided_huber(z: torch.Tensor, knee: float = 1.0) -> torch.Tensor:
    """Penalise only positive excess ``z > 0``; C1, exactly zero (value and gradient) for z <= 0."""
    a = z.clamp_min(0.0)
    return torch.where(a < knee, 0.5 * a * a / knee, a - 0.5 * knee)


def safe_sqrt(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return torch.sqrt(x.clamp_min(0.0) + eps)


def safe_log_power(p: torch.Tensor, floor_db: float = -120.0) -> torch.Tensor:
    """``10 log10(p + 10^(floor_db/10))`` in dB; finite with a bounded gradient for ``p >= 0``."""
    return 10.0 * torch.log10(p.clamp_min(0.0) + 10.0 ** (floor_db / 10.0))


db = safe_log_power


def safe_atan2(im: torch.Tensor, re: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """``atan2(im, re)`` whose value AND gradient are 0 where ``re^2 + im^2 < eps^2``.

    The masked branch receives substituted inputs (1, 0), so autograd never evaluates
    ``0 * NaN`` (torch.where alone does not protect the backward pass).
    """
    small = (re * re + im * im) < eps * eps
    re_s = torch.where(small, torch.ones_like(re), re)
    im_s = torch.where(small, torch.zeros_like(im), im)
    return torch.where(small, torch.zeros_like(re), torch.atan2(im_s, re_s))


_WINDOWS: dict[tuple, torch.Tensor] = {}


def hann_window(n: int, like: torch.Tensor, periodic: bool = True) -> torch.Tensor:
    key = (n, periodic, like.device, like.dtype)
    w = _WINDOWS.get(key)
    if w is None:
        w = torch.hann_window(n, periodic=periodic, dtype=torch.float64).to(device=like.device, dtype=like.dtype)
        if len(_WINDOWS) > 256:
            _WINDOWS.clear()
        _WINDOWS[key] = w
    return w


def safe_stft(x: torch.Tensor, n_fft: int, hop: int, win_length: Optional[int] = None,
              center: bool = True) -> torch.Tensor:
    """Complex STFT ``[B, T] -> [B, F, N]`` with a Hann window, autocast disabled.

    ``center=True`` uses reflect padding (zero padding if the signal is too short to reflect),
    so frame ``n`` is centred at sample ``n * hop``.
    """
    x = as_fp(x)
    squeeze = x.dim() == 1
    if squeeze:
        x = x[None]
    win_length = win_length or n_fft
    w = hann_window(win_length, x)
    with fp32_region(x.device.type):
        if center:
            pad = n_fft // 2
            mode = "reflect" if x.shape[-1] > pad else "constant"
            x = torch.nn.functional.pad(x[:, None], (pad, pad), mode=mode)[:, 0]
        if x.shape[-1] < n_fft:
            x = torch.nn.functional.pad(x, (0, n_fft - x.shape[-1]))
        X = torch.stft(x, n_fft, hop_length=hop, win_length=win_length, window=w, center=False,
                       return_complex=True)
    return X[0] if squeeze else X


def complex_power(X: torch.Tensor) -> torch.Tensor:
    """``|X|^2`` as ``re^2 + im^2`` (finite gradient at ``X = 0``)."""
    return X.real * X.real + X.imag * X.imag


def safe_stft_power(x: torch.Tensor, n_fft: int, hop: int, win_length: Optional[int] = None,
                    center: bool = True) -> torch.Tensor:
    """Power spectrogram ``[B, F, N]`` computed as ``X.real**2 + X.imag**2`` (never ``X.abs()**2``)."""
    return complex_power(safe_stft(x, n_fft, hop, win_length, center))


def stft_track_timing(n_fft: int, hop: int, win_length: Optional[int] = None, center: bool = True,
                      sr: int = SR) -> dict[str, float]:
    """Exact frame timing of :func:`safe_stft` (``first_center_s`` etc. for a :class:`FeatureTrack`).

    ``center=False`` frames are centred at ``n_fft / 2`` samples (21.333 ms for 2048 @ 48 kHz).
    """
    win_length = win_length or n_fft
    first = 0.0 if center else (n_fft / 2.0) / sr
    half = win_length / 2.0 / sr
    return {"first_center_s": first, "hop_s": hop / sr, "left_support_s": half, "right_support_s": half}


def sorted_quantile(v: torch.Tensor, q: Sequence[float] | torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Linear-interpolated quantiles via ``torch.sort`` (differentiable; no ``torch.quantile`` size
    limit, works on MPS).  Returns zeros (graph-connected) for an empty input."""
    q = torch.as_tensor(q, dtype=v.dtype if v.is_floating_point() else torch.float32, device=v.device)
    n = v.shape[dim]
    if n == 0:
        shape = list(v.shape)
        shape[dim] = q.numel()
        return v.new_zeros(shape) + v.sum() * 0.0
    s = torch.sort(v, dim=dim).values
    pos = q * (n - 1)
    lo = pos.floor().long().clamp(0, n - 1)
    hi = (lo + 1).clamp(max=n - 1)
    frac = pos - lo.to(pos.dtype)
    sl = s.index_select(dim, lo)
    sh = s.index_select(dim, hi)
    shape = [1] * s.dim()
    shape[dim] = -1
    return sl + frac.view(shape) * (sh - sl)


def masked_corr(a: torch.Tensor, b: torch.Tensor, w: Optional[torch.Tensor] = None, dim: int = -1,
                eps: float = 1e-6) -> torch.Tensor:
    """Weighted Pearson correlation along ``dim`` with a variance floor (finite for constant inputs)."""
    if w is None:
        w = torch.ones_like(a)
    w = w.expand_as(a).to(a.dtype)
    sw = w.sum(dim, keepdim=True).clamp_min(1e-6)
    ma = (a * w).sum(dim, keepdim=True) / sw
    mb = (b * w).sum(dim, keepdim=True) / sw
    da, dbb = a - ma, b - mb
    cov = (w * da * dbb).sum(dim) / sw.squeeze(dim)
    va = (w * da * da).sum(dim) / sw.squeeze(dim)
    vb = (w * dbb * dbb).sum(dim) / sw.squeeze(dim)
    return cov / torch.sqrt((va + eps) * (vb + eps))


def resample_mask(
    mask: Optional[torch.Tensor],
    n: int,
    like: torch.Tensor,
    first_center_s: float = 0.0,
    src_hop_s: float = 0.010,
    dst_hop_s: Optional[float] = None,
    dst_first_center_s: float = 0.0,
) -> Optional[torch.Tensor]:
    """Resample a ``[B, M]`` (or ``[B, T]``) soft mask to ``n`` frames (area / linear).

    When ``first_center_s != 0.0`` (e.g. ``1024 / 48000 = 21.333 ms`` for ``center=False`` cached
    48 kHz STFT tracks) or ``dst_hop_s`` is given, source frame centres
    ``first_center_s + i * src_hop_s`` are aligned onto destination centres
    ``dst_first_center_s + j * dst_hop_s`` via linear interpolation (MPS-safe, FP32/FP64).
    When ``first_center_s == 0.0``, ``dst_first_center_s == 0.0`` and ``dst_hop_s is None``,
    preserves exact backwards-compatible area/linear interpolation.
    """
    if mask is None:
        return None
    m = mask.to(device=like.device, dtype=like.dtype)
    if m.dim() == 1:
        m = m[None]
    M = m.shape[-1]
    if abs(float(first_center_s)) > 0.0 or abs(float(dst_first_center_s)) > 0.0 or dst_hop_s is not None:
        if M == 0 or n <= 0:
            return m.new_zeros(m.shape[0], max(n, 0))
        if M == 1:
            return m.expand(m.shape[0], n).clone()
        sh = float(src_hop_s)
        if dst_hop_s is not None:
            dh = float(dst_hop_s)
        else:
            total_s = (M - 1) * sh + 2.0 * abs(float(first_center_s))
            dh = total_s / max(n - 1, 1)
        t_dst = float(dst_first_center_s) + torch.arange(n, device=m.device, dtype=m.dtype) * dh
        idx = ((t_dst - float(first_center_s)) / sh).clamp(0.0, float(M - 1))
        i0 = idx.floor().long().clamp(0, M - 1)
        i1 = (i0 + 1).clamp(max=M - 1)
        w = idx - i0.to(m.dtype)
        return m.index_select(-1, i0) * (1.0 - w)[None, :] + m.index_select(-1, i1) * w[None, :]
    if M == n:
        return m
    mode = "area" if M > n else "linear"
    kw = {} if mode == "area" else {"align_corners": False}
    if mode == "area" and m.device.type == "mps" and (M % n != 0):
        return torch.nn.functional.interpolate(m.detach().cpu()[:, None], size=n, mode=mode, **kw)[:, 0].to(
            device=like.device, dtype=like.dtype
        )
    return torch.nn.functional.interpolate(m[:, None], size=n, mode=mode, **kw)[:, 0]


__all__ = [
    "SR", "FAMILY_IDS", "FAMILY_NAMES", "Route", "PairingType", "FeatureTrack", "SynthesisTrainingResult",
    "LossLedgerEntry", "LossPiece", "as_fp", "fp32_region", "zero_like_graph", "wmean", "pseudo_huber",
    "smooth_abs", "deadzone_huber", "one_sided_huber", "safe_sqrt", "safe_log_power", "db", "safe_atan2",
    "hann_window", "safe_stft", "complex_power", "safe_stft_power", "stft_track_timing", "sorted_quantile",
    "masked_corr", "resample_mask",
]
