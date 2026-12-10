"""hvo6 anti-Goodhart auditing: frozen-sentinel transfer and localized corruption bank.

Spec: Objective Engineering Spec Sec. 12.6 (slow evidence-based trust), 13.4 (shifted /
missing / duplicated release fixtures), 16.5; Loss Engineering Spec Sec. 11.8.

``AntiGoodhartSentinelAuditor``
    For each family, compares improvement on the 70 % ACTIVE features (seen by the loss)
    with improvement on the 30 % FROZEN SENTINEL features (never trained on).  Transfer
    ratio ``T = delta_sentinel / max(delta_active, eps)``.  ``T < 0.3`` (the family
    optimizes its own measurements without moving the held-out ones) or a distribution
    overshoot beyond the human range triggers a trust decay recommendation which is fed to
    ``FullParameterBudgetController.update_trust(..., evidence_split="controller_dev")``
    (bounded to +/-0.05 per evaluation there).

``CorruptionBank``
    Fourteen deterministic, localized waveform perturbations used to check that the
    objective penalizes known failure modes (a loss that does not increase on a corruption
    is a candidate shortcut).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

AUDIT_VERSION = "hvo6-audit-1.0"

_TRANSFER_RATIO_KEYS = ("transfer_ratio", "transfer_ratio_min", "sentinel_transfer_ratio")


def read_transfer_ratio(data: Mapping[str, Any]) -> float | None:
    """Top-level sentinel transfer ratio accepting ``transfer_ratio``, ``transfer_ratio_min``, or ``sentinel_transfer_ratio``."""
    for key in _TRANSFER_RATIO_KEYS:
        raw = data.get(key)
        if raw is None:
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val):
            return val
    return None


# ======================================================================================
# Sentinel transfer auditor
# ======================================================================================
@dataclass
class FamilyAudit:
    family: str
    delta_active: float
    delta_sentinel: float
    transfer_ratio: float | None
    overshoot_fraction: float
    decay: bool
    reasons: list[str] = field(default_factory=list)
    eps: float | None = None          # the active-improvement threshold used for this family (RT-50)
    defined: bool | None = None       # True iff T was defined (active improvement > eps AND a sentinel measurement)


class AntiGoodhartSentinelAuditor:
    """Tracks active-vs-sentinel distance-to-human across reference refreshes.

    Inputs at each refresh are *signed robust z-offsets* of the generated distribution from
    the frozen human reference (``(gen_median - human_median) / human_MAD``) per feature.
    Distance is ``max(|z| - noise_floor, 0)`` (dead zone = split-half human noise floor).
    """

    def __init__(self, partition: Mapping[str, Mapping[str, Sequence[str]]], *, noise_floor: Mapping[str, float] | None = None,
                 transfer_min: float = 0.3, overshoot_z: float = 1.0, overshoot_max_fraction: float = 0.25,
                 decay_step: float = 0.05, eps: "float | Mapping[str, float]" = 1e-6):
        """partition: ``{family: {"active": [...ids], "sentinel": [...ids]}}``.

        ``eps`` is the improvement a family's ACTIVE distance must exceed before its transfer ratio is defined: a scalar
        (legacy, shared by all families) or a per-family mapping (RT-50: measurement-noise derived, see
        :meth:`calibrate_noise`; families missing from the mapping fall back to ``eps_default``)."""
        self.partition = {f: {"active": list(v["active"]), "sentinel": list(v["sentinel"])} for f, v in partition.items()}
        for f, v in self.partition.items():
            if set(v["active"]) & set(v["sentinel"]):
                raise ValueError(f"family {f}: a feature cannot be both active and sentinel")
        self.noise_floor = dict(noise_floor or {})
        self.transfer_min = transfer_min
        self.overshoot_z = overshoot_z
        self.overshoot_max_fraction = overshoot_max_fraction
        self.decay_step = decay_step
        if isinstance(eps, Mapping):
            self.eps = 1e-6
            self.eps_by_family: dict[str, float] = {str(k): float(v) for k, v in eps.items()}
        else:
            self.eps = float(eps)
            self.eps_by_family = {}
        self.noise_report: dict[str, Any] | None = None
        self.baseline: dict[str, float] | None = None
        self.history: list[dict[str, Any]] = []

    @classmethod
    def from_bank(cls, bank: Any, **kw: Any) -> "AntiGoodhartSentinelAuditor":
        fams = sorted(set(bank.families))
        part = {f: {"active": bank.active_feature_ids(f), "sentinel": bank.sentinel_feature_ids(f)} for f in fams}
        floor = {fid: float(bank.noise_floor[i]) for i, fid in enumerate(bank.feature_ids)}
        return cls(part, noise_floor=floor, **kw)

    def state_dict(self) -> dict[str, Any]:
        """Baseline + noise calibration, so audits stay comparable across a restart (RT-50)."""
        return {"baseline": None if self.baseline is None else dict(self.baseline),
                "eps_by_family": dict(self.eps_by_family), "noise_report": self.noise_report}

    def load_state_dict(self, st: Mapping[str, Any]) -> None:
        b = st.get("baseline")
        self.baseline = None if b is None else {str(k): float(v) for k, v in b.items()}
        self.eps_by_family = {str(k): float(v) for k, v in (st.get("eps_by_family") or {}).items()}
        self.noise_report = st.get("noise_report")

    def eps_for(self, family: str) -> float:
        return max(float(self.eps_by_family.get(family, self.eps)), 0.0)

    def calibrate_noise(self, per_clip: Mapping[str, Sequence[float]],
                        summarize: Callable[[str, np.ndarray], float], *, k: float = 2.0, n_boot: int = 200,
                        seed: int = 20260610) -> dict[str, Any]:
        """RT-50: derive per-family ``eps_f = k * SE_f`` from MEASUREMENT NOISE at the baseline refresh.

        ``per_clip[fid]`` = the per-clip values of one feature over the audit clips (same clip order for every
        feature); ``summarize(fid, values) -> z`` turns a clip sample into the family-input the auditor uses
        (e.g. the signed robust z of the median, or the mean metric).  The clips are resampled with replacement
        ``n_boot`` times (fixed seed); the standard error of each family's mean active (and sentinel) distance over the
        resamples is SE_f.  Nothing here looks at outcomes (later refreshes).  The result is stored on the auditor
        (``eps_by_family``, ``noise_report``) and returned for logging."""
        if n_boot < 200:
            raise ValueError("n_boot must be >= 200")
        cols = {f: np.asarray(v, dtype=np.float64) for f, v in per_clip.items() if len(v) > 0}
        n = max((len(v) for v in cols.values()), default=0)
        cols = {f: v for f, v in cols.items() if len(v) == n}
        if n < 2:
            raise ValueError("need >= 2 audit clips to estimate measurement noise")
        rng = np.random.default_rng(int(seed))
        idx = rng.integers(0, n, size=(int(n_boot), n))
        se_a: dict[str, float] = {}
        se_s: dict[str, float] = {}
        eps: dict[str, float] = {}
        for fam, ids in self.partition.items():
            draws_a: list[float] = []
            draws_s: list[float] = []
            for b in range(int(n_boot)):
                z = {fid: summarize(fid, cols[fid][idx[b]]) for fid in list(ids["active"]) + list(ids["sentinel"]) if fid in cols}
                da, ds = self._mean_dist(ids["active"], z), self._mean_dist(ids["sentinel"], z)
                if da is not None and math.isfinite(da):
                    draws_a.append(da)
                if ds is not None and math.isfinite(ds):
                    draws_s.append(ds)
            if len(draws_a) >= 2:
                se_a[fam] = float(np.std(draws_a, ddof=1))
                eps[fam] = max(float(k) * se_a[fam], 1e-12)
            if len(draws_s) >= 2:
                se_s[fam] = float(np.std(draws_s, ddof=1))
        self.eps_by_family = eps
        self.noise_report = {"method": "bootstrap_over_audit_clips", "k": float(k), "n_boot": int(n_boot), "seed": int(seed),
                             "n_clips": int(n), "se_active": se_a, "se_sentinel": se_s, "eps_active": dict(eps)}
        return self.noise_report

    def _dist(self, fid: str, z: float) -> float:
        return max(abs(z) - self.noise_floor.get(fid, 0.0), 0.0)

    def _mean_dist(self, ids: Sequence[str], z: Mapping[str, float]) -> float | None:
        vals = [self._dist(i, float(z[i])) for i in ids if i in z and math.isfinite(float(z[i]))]
        return float(np.mean(vals)) if vals else None

    def record_refresh(self, z_offsets: Mapping[str, float], *, step: int | None = None) -> dict[str, FamilyAudit]:
        """Record one refresh.  The first call sets the baseline and returns no decay."""
        z = {k: float(v) for k, v in z_offsets.items()}
        if self.baseline is None:
            self.baseline = dict(z)
            self.history.append({"step": step, "baseline": True})
            return {}
        out: dict[str, FamilyAudit] = {}
        for fam, ids in self.partition.items():
            a0, a1 = self._mean_dist(ids["active"], self.baseline), self._mean_dist(ids["active"], z)
            s0, s1 = self._mean_dist(ids["sentinel"], self.baseline), self._mean_dist(ids["sentinel"], z)
            if a0 is None or a1 is None:
                continue
            d_act = a0 - a1  # positive = active features moved towards human
            eps_f = self.eps_for(fam)
            d_sen = (s0 - s1) if (s0 is not None and s1 is not None) else float("nan")
            reasons: list[str] = []
            T: float | None = None
            # T is UNDEFINED (neither pass nor fail) unless the active improvement exceeds the family's eps
            if d_act > eps_f and math.isfinite(d_sen):
                T = d_sen / max(d_act, eps_f)
                if T < self.transfer_min:
                    reasons.append(f"transfer_ratio {T:.3f} < {self.transfer_min}")
            elif d_act > eps_f:
                reasons.append("no_sentinel_features")
            # Overshoot: feature pushed through the human range to the other side.
            n_over = 0
            n_all = 0
            for fid in list(ids["active"]) + list(ids["sentinel"]):
                if fid not in z or fid not in self.baseline:
                    continue
                n_all += 1
                zb, zc = self.baseline[fid], z[fid]
                beyond = abs(zc) - self.noise_floor.get(fid, 0.0) > self.overshoot_z
                if beyond and (np.sign(zc) != np.sign(zb)) and zb != 0:
                    n_over += 1
            frac = n_over / n_all if n_all else 0.0
            if frac > self.overshoot_max_fraction:
                reasons.append(f"overshoot_fraction {frac:.3f} > {self.overshoot_max_fraction}")
            out[fam] = FamilyAudit(fam, d_act, d_sen, T, frac, bool(reasons), reasons, eps=eps_f, defined=T is not None)
        self.history.append({"step": step, "families": {f: vars(a) for f, a in out.items()}})
        return out

    def trust_deltas(self, audits: Mapping[str, FamilyAudit]) -> dict[str, float]:
        """Recommended (negative) trust changes; never positive -- recovery needs a separate
        controlled re-evaluation, not the absence of a sentinel alarm."""
        return {f: -self.decay_step for f, a in audits.items() if a.decay}

    def apply_to(self, controller: Any, audits: Mapping[str, FamilyAudit]) -> dict[str, float]:
        deltas = self.trust_deltas(audits)
        if deltas:
            controller.update_trust(deltas, evidence_split="controller_dev", reason="sentinel_audit")
        return deltas

    def family_transfer(self, audits: Mapping[str, FamilyAudit]) -> float | None:
        """Aggregate T (min over families with DEFINED T) for the rho schedule gate; ``None`` when no family is
        defined (the schedule then holds: it neither rises nor halves)."""
        ts = [a.transfer_ratio for a in audits.values() if a.transfer_ratio is not None]
        return min(ts) if ts else None

    def defined_summary(self, audits: Mapping[str, FamilyAudit]) -> dict[str, Any]:
        """How many of the monitored families had a defined T at this refresh (flag when fewer than half)."""
        n_total = len(self.partition)
        defined = sorted(f for f, a in audits.items() if a.transfer_ratio is not None)
        return {"n_defined": len(defined), "defined_families": defined, "n_families": n_total,
                "n_audited": len(audits), "fewer_than_half_defined": bool(2 * len(defined) < n_total),
                "eps_by_family": {f: a.eps for f, a in audits.items()}}


# ======================================================================================
# Localized corruption bank (14 kinds)
# ======================================================================================
def _fade(n: int, fade: int) -> np.ndarray:
    w = np.ones(n)
    fade = min(fade, n // 2)
    if fade > 0:
        r = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
        w[:fade] = r
        w[n - fade :] = r[::-1]
    return w


def _band_gain(x: np.ndarray, sr: int, gain_fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(x.size, 1.0 / sr)
    return np.fft.irfft(X * gain_fn(f), n=x.size)


def _estimate_period(x: np.ndarray, sr: int, fmin: float = 60.0, fmax: float = 400.0) -> int:
    x = x - x.mean()
    lo, hi = int(sr / fmax), int(sr / fmin)
    if x.size < hi * 2:
        return max(lo, 1)
    ac = np.correlate(x, x, mode="full")[x.size - 1 :]
    return int(lo + np.argmax(ac[lo:hi]))


@dataclass
class Corruption:
    kind: str
    variant: str
    wave: np.ndarray
    region: tuple[int, int]  # samples [start, end) of the *input* where the change applies
    localized: bool
    meta: dict[str, Any] = field(default_factory=dict)


class CorruptionBank:
    """Fourteen localized perturbations.  All are deterministic given ``seed``.

    ``events`` passed to ``generate`` is a mapping of region names to ``(start, end)`` sample
    ranges: ``consonant``, ``release``, ``onset``, ``pause``, ``voiced``, ``fricative``,
    ``breath``, ``breath_target`` (any missing region falls back to a central default).
    """

    KINDS: tuple[str, ...] = (
        "missing_consonant",       # variants: missing | attenuated
        "shifted_release_10ms",
        "smeared_onset",
        "collapsed_pause",
        "flattened_pitch",
        "octave_error",
        "frication_level",         # variants: excess | deficient
        "stationary_noise",
        "periodic_hf_clock_10ms",
        "muted_ending",
        "channel_tilt_3db_oct",
        "clipping",
        "ridge_12khz",
        "breath_duplication",
    )
    VARIANTS: dict[str, tuple[str, ...]] = {"missing_consonant": ("missing", "attenuated"),
                                            "frication_level": ("excess", "deficient")}

    def __init__(self, sr: int = 48_000, seed: int = 937):
        self.sr = sr
        self.seed = seed

    def _region(self, events: Mapping[str, tuple[int, int]], name: str, n: int, frac: tuple[float, float]) -> tuple[int, int]:
        if name in events:
            a, b = events[name]
        else:
            a, b = int(frac[0] * n), int(frac[1] * n)
        a, b = max(0, int(a)), min(n, int(b))
        if b <= a:
            raise ValueError(f"empty region {name}")
        return a, b

    def generate(self, kind: str, wave: np.ndarray, events: Mapping[str, tuple[int, int]] | None = None,
                 variant: str | None = None) -> Corruption:
        if kind not in self.KINDS:
            raise KeyError(kind)
        variant = variant or self.VARIANTS.get(kind, ("default",))[0]
        if kind in self.VARIANTS and variant not in self.VARIANTS[kind]:
            raise ValueError(f"unknown variant {variant} for {kind}")
        x = np.asarray(wave, dtype=np.float64).copy()
        ev = dict(events or {})
        n, sr = x.size, self.sr
        rng = np.random.default_rng([self.seed, self.KINDS.index(kind)])
        fade = int(0.002 * sr)
        ms10 = int(0.010 * sr)

        if kind == "missing_consonant":
            a, b = self._region(ev, "consonant", n, (0.40, 0.45))
            g = 0.0 if variant == "missing" else 10 ** (-12 / 20)
            w = 1.0 - (1.0 - g) * _fade(b - a, fade)
            x[a:b] *= w
            return Corruption(kind, variant, x, (a, b), True, {"gain": g})
        if kind == "shifted_release_10ms":
            a, b = self._region(ev, "release", n, (0.30, 0.34))
            lo, hi = a, min(n, b + ms10)
            seg = x[lo:hi].copy()
            shifted = np.zeros_like(seg)
            shifted[ms10:] = seg[: seg.size - ms10]
            # fill the gap with the pre-release level (closure) = zeros-like silence, crossfaded
            w = _fade(seg.size, fade)
            x[lo:hi] = seg * (1 - w) + shifted * w
            return Corruption(kind, variant, x, (lo, hi), True, {"shift_samples": ms10})
        if kind == "smeared_onset":
            a, b = self._region(ev, "onset", n, (0.20, 0.25))
            L = max(3, int(0.015 * sr))
            k = np.hanning(L)
            k /= k.sum()
            sm = np.convolve(x[a:b], k, mode="same")
            ramp = np.linspace(0.0, 1.0, b - a) ** 2  # slow attack replaces sharp onset
            x[a:b] = sm * ramp
            return Corruption(kind, variant, x, (a, b), True, {"smooth_ms": 15})
        if kind == "collapsed_pause":
            a, b = self._region(ev, "pause", n, (0.48, 0.56))
            keep = max(int(0.2 * (b - a)), 2 * fade)
            mid = a + keep // 2
            y = np.concatenate([x[:mid], x[b - (keep - keep // 2) :]])
            return Corruption(kind, variant, y, (a, b), True, {"removed_samples": n - y.size})
        if kind == "flattened_pitch":
            a, b = self._region(ev, "voiced", n, (0.60, 0.70))
            seg = x[a:b]
            T0 = _estimate_period(seg, sr)
            c = seg.size // 2
            period = seg[c : c + T0]
            tiled = np.resize(period, seg.size)
            env = np.sqrt(np.convolve(seg**2, np.ones(T0) / T0, mode="same") + 1e-12)
            env_t = np.sqrt(np.convolve(tiled**2, np.ones(T0) / T0, mode="same") + 1e-12)
            y = tiled * env / env_t
            w = _fade(seg.size, fade)
            x[a:b] = seg * (1 - w) + y * w
            return Corruption(kind, variant, x, (a, b), True, {"period": T0})
        if kind == "octave_error":
            a, b = self._region(ev, "voiced", n, (0.60, 0.70))
            seg = x[a:b]
            up = np.resize(seg[::2], seg.size)  # +1 octave (period halved)
            w = _fade(seg.size, fade)
            x[a:b] = seg * (1 - w) + up * w
            return Corruption(kind, variant, x, (a, b), True, {"ratio": 2.0})
        if kind == "frication_level":
            a, b = self._region(ev, "fricative", n, (0.10, 0.16))
            seg = x[a:b]
            if variant == "excess":
                noise = _band_gain(rng.standard_normal(seg.size), sr, lambda f: (f > 4000).astype(float))
                hf = _band_gain(seg, sr, lambda f: (f > 4000).astype(float))
                lvl = max(np.sqrt(np.mean(hf**2)), 1e-4)
                y = seg + 2.0 * lvl * noise / max(np.sqrt(np.mean(noise**2)), 1e-12)
            else:
                y = _band_gain(seg, sr, lambda f: np.where(f > 4000, 10 ** (-12 / 20), 1.0))
            w = _fade(seg.size, fade)
            x[a:b] = seg * (1 - w) + y * w
            return Corruption(kind, variant, x, (a, b), True, {})
        if kind == "stationary_noise":
            rms = max(np.sqrt(np.mean(x**2)), 1e-6)
            noise = rng.standard_normal(n)
            x = x + noise * rms * 10 ** (-30 / 20)
            return Corruption(kind, variant, x, (0, n), False, {"snr_db": 30})
        if kind == "periodic_hf_clock_10ms":
            imp = np.zeros(n)
            imp[::ms10] = 1.0
            hf = _band_gain(imp, sr, lambda f: (f > 8000).astype(float))
            rms = max(np.sqrt(np.mean(x**2)), 1e-6)
            x = x + hf * rms * 0.05 / max(np.sqrt(np.mean(hf**2)), 1e-12)
            return Corruption(kind, variant, x, (0, n), False, {"period_samples": ms10})
        if kind == "muted_ending":
            L = min(n, int(0.150 * sr))
            x[n - L :] *= np.linspace(1.0, 0.0, L) ** 3
            return Corruption(kind, variant, x, (n - L, n), True, {"ms": 150})
        if kind == "channel_tilt_3db_oct":
            def tilt(f: np.ndarray) -> np.ndarray:
                ff = np.maximum(f, 20.0)
                return 10 ** (-3.0 * np.log2(ff / 1000.0) / 20.0)
            x = _band_gain(x, sr, tilt)
            return Corruption(kind, variant, x, (0, n), False, {"db_per_octave": -3.0})
        if kind == "clipping":
            lim = 0.3 * float(np.max(np.abs(x)))
            x = np.clip(x, -lim, lim)
            return Corruption(kind, variant, x, (0, n), False, {"limit": lim})
        if kind == "ridge_12khz":
            a, b = self._region(ev, "fricative", n, (0.10, 0.16))
            t = np.arange(b - a) / sr
            rms = max(np.sqrt(np.mean(x[a:b] ** 2)), 1e-4)
            x[a:b] += _fade(b - a, fade) * rms * 0.5 * np.sin(2 * np.pi * 12_000 * t)
            return Corruption(kind, variant, x, (a, b), True, {"freq_hz": 12_000})
        if kind == "breath_duplication":
            a, b = self._region(ev, "breath", n, (0.02, 0.07))
            L = b - a
            ta, _ = self._region(ev, "breath_target", n, (0.80, 0.85))
            ta = min(ta, n - L)
            w = _fade(L, fade)
            x[ta : ta + L] = x[ta : ta + L] * (1 - w) + x[a:b] * w  # exact template copy
            return Corruption(kind, variant, x, (ta, ta + L), True, {"source": (a, b)})
        raise AssertionError(kind)  # pragma: no cover

    def generate_all(self, wave: np.ndarray, events: Mapping[str, tuple[int, int]] | None = None,
                     include_variants: bool = False) -> list[Corruption]:
        out = []
        for k in self.KINDS:
            for v in (self.VARIANTS.get(k, ("default",)) if include_variants else (None,)):
                out.append(self.generate(k, wave, events, v))
        return out

    def sensitivity(self, loss_fn: Callable[[np.ndarray], float], wave: np.ndarray,
                    events: Mapping[str, tuple[int, int]] | None = None, margin: float = 0.0) -> dict[str, dict[str, float]]:
        """Loss increase per corruption; ``insensitive`` flags candidate Goodhart shortcuts."""
        base = float(loss_fn(np.asarray(wave, dtype=np.float64)))
        out = {}
        for c in self.generate_all(wave, events, include_variants=True):
            v = float(loss_fn(c.wave))
            out[f"{c.kind}:{c.variant}"] = {"delta": v - base, "insensitive": float(not (v - base > margin))}
        return out


__all__ = ["AUDIT_VERSION", "FamilyAudit", "AntiGoodhartSentinelAuditor", "Corruption", "CorruptionBank"]
