"""hvo6 frozen human reference bank + deterministic dataset partitioner.

Spec: Objective Engineering Spec Sec. 14.3 / 14.4, Loss Engineering Spec Sec. 12.

``ReferenceBankV6`` stores *frozen* robust statistics of human-corpus features:

* median, MAD (scaled by 1.4826), IQR, a 65-point quantile table,
* Ledoit-Wolf shrinkage covariance of robust-standardized features and its symmetric
  whitening matrix ``W = Sigma^{-1/2}``,
* split-half human noise floor ``delta_f`` (session-grouped, robust units),
* reliability ``r_f`` = split-half agreement x VIF penalty x channel invariance,
  with variance-inflation factor ``vif`` and channel invariance ``c_f`` stored separately,
* a stratified 70 % Active / 30 % Frozen-Sentinel feature partition (per family).

Frozen sentinels are never exposed to the training objective; they only audit transfer
(see ``audit.AntiGoodhartSentinelAuditor``).

Serialization: ``<prefix>.safetensors`` (numeric arrays) + ``<prefix>.json`` (metadata,
feature IDs, partition, SHA-256 of the tensor file, verified on load).

``partition_dataset`` assigns records to ``train / controller_dev / model_select /
locked_test`` deterministically, grouped by session and normalized text (union-find), with
strict exclusion of ``panel_uids_exclude_from_training.txt``.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

BANK_VERSION = "hvo6-reference-bank-1.0"
N_QUANTILES = 65
MAD_TO_SIGMA = 1.4826
SPLITS = ("train", "controller_dev", "model_select", "locked_test")


def _h(*parts: Any) -> int:
    d = hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(d[:8], "big")


def _u01(*parts: Any) -> float:
    return _h(*parts) / 2.0**64


def ledoit_wolf(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf shrinkage towards scaled identity (X already centred). Returns (cov, shrinkage)."""
    n, p = X.shape
    if n < 2:
        return np.eye(p), 1.0
    S = X.T @ X / n
    mu = np.trace(S) / p
    F_ = mu * np.eye(p)
    d2 = np.sum((S - F_) ** 2)
    b2 = 0.0
    for i in range(n):
        xi = X[i : i + 1]
        b2 += np.sum((xi.T @ xi - S) ** 2)
    b2 /= n * n
    b2 = min(b2, d2)
    shrink = 1.0 if d2 == 0 else b2 / d2
    return shrink * F_ + (1 - shrink) * S, float(shrink)


def inv_sqrt_psd(C: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    w, V = np.linalg.eigh((C + C.T) / 2)
    w = np.maximum(w, floor * max(float(w.max()), 1e-300))
    return (V / np.sqrt(w)) @ V.T


@dataclass
class ReferenceBankV6:
    feature_ids: list[str]
    families: list[str]
    median: np.ndarray
    mad: np.ndarray
    iqr: np.ndarray
    quantiles: np.ndarray  # [F, 65]
    covariance: np.ndarray  # robust-standardized, shrunk
    whitening: np.ndarray  # W = Sigma^{-1/2}
    shrinkage: float
    noise_floor: np.ndarray  # delta_f (robust units)
    split_half_reliability: np.ndarray
    vif: np.ndarray
    channel_invariance: np.ndarray
    reliability: np.ndarray  # r_f per feature
    partition: dict[str, str]  # feature_id -> "active" | "sentinel"
    n_samples: int
    n_sessions: int
    metadata: dict[str, Any] = field(default_factory=dict)

    # -------------------------------------------------------------------------------
    @classmethod
    def fit(cls, X: np.ndarray, feature_ids: Sequence[str], families: Sequence[str], *, session_ids: Sequence[str],
            channel_ids: Sequence[str] | None = None, durations_s: Sequence[float] | None = None,
            sentinel_fraction: float = 0.30, seed: int = 6,
            n_split_half: int = 16, vif_max: float = 10.0, metadata: Mapping[str, Any] | None = None) -> "ReferenceBankV6":
        X = np.asarray(X, dtype=np.float64)
        N, Fn = X.shape
        if len(feature_ids) != Fn or len(families) != Fn or len(session_ids) != N:
            raise ValueError("shape mismatch between X, feature_ids, families and session_ids")
        if len(set(feature_ids)) != Fn:
            raise ValueError("duplicate feature ids")
        if not np.all(np.isfinite(X)):
            raise ValueError("reference features must be finite (filter upstream, do not impute silently)")
        med = np.median(X, axis=0)
        mad = MAD_TO_SIGMA * np.median(np.abs(X - med), axis=0)
        q25, q75 = np.percentile(X, [25, 75], axis=0)
        iqr = q75 - q25
        scale = np.where(mad > 1e-12, mad, np.where(iqr > 1e-12, iqr / 1.349, 1.0))
        quant = np.quantile(X, np.linspace(0.0, 1.0, N_QUANTILES), axis=0).T.copy()
        Z = (X - med) / scale
        Zc = np.clip(Z, -6.0, 6.0)  # winsorized for second-order statistics
        Zc = Zc - Zc.mean(axis=0)
        cov, shrink = ledoit_wolf(Zc)
        W = inv_sqrt_psd(cov)

        # VIF from the shrunk correlation matrix.
        d = np.sqrt(np.diag(cov))
        corr = cov / np.outer(d, d)
        vif = np.diag(np.linalg.inv(corr)) if Fn > 1 else np.ones(1)

        sessions = np.asarray([str(s) for s in session_ids])
        uniq = sorted(set(sessions.tolist()))
        # Split-half noise floor and reliability (session-grouped, deterministic splits).
        deltas = []
        rels = []
        for k in range(n_split_half):
            if len(uniq) >= 2:
                order = sorted(uniq, key=lambda s: _h(seed, "split", k, s))
                half = set(order[: len(order) // 2])
                a = np.array([s in half for s in sessions])
            else:  # one session: fall back to utterance-level halves (documented, less strict)
                a = np.array([_h(seed, "split", k, i) % 2 == 0 for i in range(N)])
            if a.all() or (~a).all():
                continue
            ma, mb = np.median(Z[a], axis=0), np.median(Z[~a], axis=0)
            deltas.append(np.abs(ma - mb))
            # Split-half agreement of session-half medians in robust units: 1 - |med_A - med_B|, clipped.
            rels.append(np.minimum(1.0, np.maximum(0.0, 1.0 - np.abs(ma - mb))))
        noise_floor = np.mean(deltas, axis=0) if deltas else np.ones(Fn)
        sh_rel = np.mean(rels, axis=0) if rels else np.zeros(Fn)

        # Channel invariance: 1 - between-channel spread of medians in robust units.
        if channel_ids is not None and len(set(channel_ids)) > 1:
            ch = np.asarray([str(c) for c in channel_ids])
            meds = np.stack([np.median(Z[ch == c], axis=0) for c in sorted(set(ch.tolist()))])
            chan = np.clip(1.0 - (meds.max(axis=0) - meds.min(axis=0)), 0.0, 1.0)
        else:
            chan = np.ones(Fn)
        vif_pen = np.minimum(1.0, vif_max / np.maximum(vif, 1e-12))
        # Length-leakage reliability penalty max(0, 1 - 2*|rho_{l,f}|) (auth_spec §5.1)
        if durations_s is not None and len(durations_s) == N:
            dur = np.asarray(durations_s, dtype=np.float64)
            dur_c = dur - dur.mean()
            dur_sd = float(np.sqrt(np.mean(dur_c * dur_c)))
            if dur_sd > 1e-9:
                xc = Zc - Zc.mean(axis=0, keepdims=True)
                xsd = np.sqrt(np.mean(xc * xc, axis=0))
                rho_l = np.where(xsd > 1e-9, np.mean(xc * dur_c[:, None], axis=0) / np.maximum(xsd * dur_sd, 1e-12), 0.0)
                len_inv = np.clip(1.0 - 2.0 * np.abs(rho_l), 0.0, 1.0)
            else:
                len_inv = np.ones(Fn)
        else:
            len_inv = np.ones(Fn)
        reliability = np.clip(sh_rel * vif_pen * chan * len_inv, 0.0, 1.0)

        partition = stratified_sentinel_partition(feature_ids, families, sentinel_fraction=sentinel_fraction, seed=seed)
        meta = {"version": BANK_VERSION, "seed": seed, "sentinel_fraction": sentinel_fraction,
                "n_split_half": n_split_half, "vif_max": vif_max, **dict(metadata or {})}
        return cls(list(feature_ids), list(families), med, mad, iqr, quant, cov, W, shrink, noise_floor, sh_rel, vif, chan,
                   reliability, partition, N, len(uniq), meta)

    # -------------------------------------------------------------------------------
    def index(self, fid: str) -> int:
        return self.feature_ids.index(fid)

    def active_feature_ids(self, family: str | None = None) -> list[str]:
        return [f for f, fam in zip(self.feature_ids, self.families)
                if self.partition[f] == "active" and (family is None or fam == family)]

    def sentinel_feature_ids(self, family: str | None = None) -> list[str]:
        return [f for f, fam in zip(self.feature_ids, self.families)
                if self.partition[f] == "sentinel" and (family is None or fam == family)]

    def robust_z(self, values: np.ndarray, fids: Sequence[str] | None = None) -> np.ndarray:
        idx = [self.index(f) for f in fids] if fids is not None else list(range(len(self.feature_ids)))
        scale = np.where(self.mad[idx] > 1e-12, self.mad[idx], np.where(self.iqr[idx] > 1e-12, self.iqr[idx] / 1.349, 1.0))
        return (np.asarray(values, dtype=np.float64) - self.median[idx]) / scale

    def family_reliability(self, family: str, active_only: bool = True) -> float:
        ids = self.active_feature_ids(family) if active_only else [f for f, fam in zip(self.feature_ids, self.families) if fam == family]
        if not ids:
            return 0.0
        return float(np.median([self.reliability[self.index(f)] for f in ids]))

    def family_noise_floor(self, family: str) -> float:
        ids = self.active_feature_ids(family)
        return float(np.median([self.noise_floor[self.index(f)] for f in ids])) if ids else math.inf

    def training_view(self) -> dict[str, np.ndarray]:
        """Statistics the training objective may use: ACTIVE features only (sentinels hidden)."""
        idx = [self.index(f) for f in self.active_feature_ids()]
        return {"feature_ids": np.array([self.feature_ids[i] for i in idx]), "median": self.median[idx],
                "mad": self.mad[idx], "quantiles": self.quantiles[idx], "noise_floor": self.noise_floor[idx],
                "reliability": self.reliability[idx]}

    # -------------------------------------------------------------------------------
    _ARRAYS = ("median", "mad", "iqr", "quantiles", "covariance", "whitening", "noise_floor", "split_half_reliability",
               "vif", "channel_invariance", "reliability")

    def save(self, prefix: str | os.PathLike) -> tuple[Path, Path]:
        from safetensors.numpy import save_file

        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        st = prefix.with_suffix(".safetensors")
        js = prefix.with_suffix(".json")
        save_file({k: np.ascontiguousarray(getattr(self, k), dtype=np.float64) for k in self._ARRAYS}, str(st),
                  metadata={"version": BANK_VERSION})
        digest = hashlib.sha256(st.read_bytes()).hexdigest()
        js.write_text(json.dumps({
            "version": BANK_VERSION, "feature_ids": self.feature_ids, "families": self.families,
            "partition": self.partition, "shrinkage": self.shrinkage, "n_samples": self.n_samples,
            "n_sessions": self.n_sessions, "metadata": self.metadata, "tensor_sha256": digest,
        }, indent=2, sort_keys=True) + "\n")
        return st, js

    @classmethod
    def load(cls, prefix: str | os.PathLike) -> "ReferenceBankV6":
        from safetensors.numpy import load_file

        prefix = Path(prefix)
        st = prefix.with_suffix(".safetensors")
        meta = json.loads(prefix.with_suffix(".json").read_text())
        digest = hashlib.sha256(st.read_bytes()).hexdigest()
        if digest != meta["tensor_sha256"]:
            raise ValueError("reference bank tensor file hash mismatch (bank is immutable)")
        arrs = load_file(str(st))
        return cls(meta["feature_ids"], meta["families"], *[arrs[k] for k in cls._ARRAYS[:6]], meta["shrinkage"],
                   *[arrs[k] for k in cls._ARRAYS[6:]], meta["partition"], meta["n_samples"], meta["n_sessions"],
                   meta["metadata"])


def stratified_sentinel_partition(feature_ids: Sequence[str], families: Sequence[str], *, sentinel_fraction: float = 0.30,
                                  seed: int = 6) -> dict[str, str]:
    """Deterministic per-family 70/30 Active/Sentinel split (order-independent, hash-ranked).

    Families with >= 2 features always keep >= 1 active and >= 1 sentinel feature.
    """
    by_fam: dict[str, list[str]] = {}
    for f, fam in zip(feature_ids, families):
        by_fam.setdefault(fam, []).append(f)
    out: dict[str, str] = {}
    for fam, ids in by_fam.items():
        ranked = sorted(ids, key=lambda f: (_h(seed, "sentinel", fam, f), f))
        n = len(ranked)
        k = int(round(sentinel_fraction * n))
        if n >= 2:
            k = min(max(k, 1), n - 1)
        else:
            k = 0
        for i, f in enumerate(ranked):
            out[f] = "sentinel" if i < k else "active"
    return out


# ======================================================================================
# Deterministic 4-split dataset partitioner
# ======================================================================================
def normalize_text_key(text: str) -> str:
    """Text/template family key: case-, punctuation-, whitespace- and digit-value-insensitive."""
    t = unicodedata.normalize("NFKC", text).lower()
    t = re.sub(r"\d+", "#", t)
    t = re.sub(r"[^\w#]+", " ", t)
    return " ".join(t.split())


def load_exclusion_list(path: str | os.PathLike | None) -> set[str]:
    if path is None:
        return set()
    out = set()
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.add(line)
    return out


class _DSU:
    def __init__(self) -> None:
        self.p: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            self.p[rb] = ra


@dataclass
class DatasetPartition:
    splits: dict[str, list[str]]
    group_of: dict[str, str]
    excluded: list[str]
    forced_locked_groups: list[str]
    manifest: dict[str, Any]

    def split_of(self, uid: str) -> str | None:
        for s, uids in self.splits.items():
            if uid in uids:
                return s
        return None


def partition_dataset(records: Iterable[Mapping[str, Any]], *, fractions: Sequence[float] = (0.70, 0.10, 0.10, 0.10),
                      seed: int = 6, exclude_uids: Iterable[str] | None = None, exclude_path: str | os.PathLike | None = None,
                      group_by: Sequence[str] = ("session", "text"), exclusion_mode: str = "lock_group") -> DatasetPartition:
    """Assign each record ``{"uid", "session_id"?, "text"?}`` to one of four splits.

    Grouping: union-find over shared session and shared normalized text, so alternate speed
    versions / repeated readings / a whole session can never straddle splits.

    Exclusion (``panel_uids_exclude_from_training.txt``):
      * ``"lock_group"`` (default): the whole group of an excluded uid goes to ``locked_test``
        and excluded uids themselves are removed from every split.
      * ``"drop"``: excluded uids are removed; their group is still barred from ``train``.
    In every mode an excluded uid never appears in ``train``, ``controller_dev`` or
    ``model_select`` -- asserted before returning.
    """
    if len(fractions) != 4 or abs(sum(fractions) - 1.0) > 1e-9 or min(fractions) < 0:
        raise ValueError("fractions must be four nonnegative values summing to 1")
    if exclusion_mode not in ("lock_group", "drop"):
        raise ValueError("exclusion_mode must be 'lock_group' or 'drop'")
    excluded = set(exclude_uids or ()) | load_exclusion_list(exclude_path)
    recs = list(records)
    uids = [str(r["uid"]) for r in recs]
    if len(set(uids)) != len(uids):
        raise ValueError("duplicate uids")
    dsu = _DSU()
    for r in recs:
        u = f"u:{r['uid']}"
        dsu.find(u)
        if "session" in group_by and r.get("session_id") not in (None, ""):
            dsu.union(u, f"s:{r['session_id']}")
        if "text" in group_by and r.get("text"):
            dsu.union(u, f"t:{normalize_text_key(str(r['text']))}")
    group_of = {str(r["uid"]): dsu.find(f"u:{r['uid']}") for r in recs}
    locked_groups = sorted({group_of[u] for u in uids if u in excluded})
    cum = np.cumsum(fractions)
    splits: dict[str, list[str]] = {s: [] for s in SPLITS}
    for u in sorted(uids):
        if u in excluded:
            continue
        g = group_of[u]
        if g in locked_groups:
            if exclusion_mode == "lock_group":
                splits["locked_test"].append(u)
                continue
            x = _u01(seed, "group", g)
            # "drop" mode: assign among non-training splits only.
            rest = [s for s in SPLITS if s != "train"]
            splits[rest[int(x * len(rest)) % len(rest)]].append(u)
            continue
        x = _u01(seed, "group", g)
        idx = int(np.searchsorted(cum, x, side="right"))
        splits[SPLITS[min(idx, 3)]].append(u)
    for s in ("train", "controller_dev", "model_select"):
        assert not (set(splits[s]) & excluded), "excluded uid leaked into a non-locked split"
    assert not (set(splits["train"]) & {u for u in uids if group_of[u] in locked_groups})
    manifest = {
        "version": BANK_VERSION, "seed": seed, "fractions": list(fractions), "group_by": list(group_by),
        "exclusion_mode": exclusion_mode, "n_records": len(uids), "n_excluded": len(excluded & set(uids)),
        "counts": {s: len(v) for s, v in splits.items()},
        "digest": hashlib.sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest(),
    }
    return DatasetPartition(splits, group_of, sorted(excluded & set(uids)), locked_groups, manifest)


__all__ = [
    "BANK_VERSION", "N_QUANTILES", "SPLITS", "ReferenceBankV6", "stratified_sentinel_partition", "partition_dataset",
    "DatasetPartition", "normalize_text_key", "load_exclusion_list", "ledoit_wolf", "inv_sqrt_psd",
]
