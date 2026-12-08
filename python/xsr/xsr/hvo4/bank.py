"""Human reference bank for HVO-4.

One file holds, for every descriptor (optionally per context, key `descriptor@context`):
  v.<key>   the human values themselves (float32, capped), so any statistic can be recomputed
  sh.<key>  the noise floor s_H(n) at `dhnd.SH_SIZES`
and a JSON manifest (in the safetensors metadata) with counts, median, MAD, the source split,
and a SHA-256 over the values so a gate can prove which bank it used.

Contexts with fewer than `min_count` values are not written; lookups then fall back to the
bare descriptor (`dhnd.resolve_key`).
"""
from __future__ import annotations

import hashlib
import json
from typing import Mapping

import numpy as np

from xsr.hvo4.dhnd import SH_SIZES, noise_floor_table, resolve_key

FORMAT = "xsr.hvo4.refbank/1"


class ReferenceBank:
    def __init__(self, values: dict[str, np.ndarray], tables: dict[str, np.ndarray], meta: dict):
        self._v = values
        self._t = tables
        self.meta = meta

    # -- construction ---------------------------------------------------------------------------
    @classmethod
    def build(
        cls,
        samples: Mapping[str, np.ndarray],
        *,
        source: str,
        min_count: int = 200,
        cap: int = 20000,
        seed: int = 20261208,
        extra_meta: dict | None = None,
        groups: Mapping[str, np.ndarray] | None = None,
    ) -> "ReferenceBank":
        """`samples`: key -> 1-D array. Bare descriptors need `min_count // 4` values, contexts
        need `min_count`; anything smaller is dropped and reported in the manifest.
        `groups`: key -> one id per value (e.g. utterance index) for a clustered noise floor."""
        rng = np.random.default_rng(seed)
        values: dict[str, np.ndarray] = {}
        tables: dict[str, np.ndarray] = {}
        stats: dict[str, dict] = {}
        dropped: dict[str, int] = {}
        for key in sorted(samples):
            v = np.asarray(samples[key], dtype=np.float64).reshape(-1)
            g = np.asarray(groups[key]).reshape(-1) if groups and key in groups else None
            keep = np.isfinite(v)
            v = v[keep]
            g = g[keep] if g is not None else None
            need = min_count if "@" in key else max(min_count // 4, 20)
            if len(v) < need:
                dropped[key] = int(len(v))
                continue
            if len(v) > cap:
                pick = rng.choice(len(v), size=cap, replace=False)
                v = v[pick]
                g = g[pick] if g is not None else None
            order = np.argsort(v, kind="stable")
            v = v[order]
            g = g[order] if g is not None else None
            med = float(np.median(v))
            values[key] = v.astype(np.float32)
            tables[key] = noise_floor_table(v, seed=seed, groups=g)
            stats[key] = {"n": int(len(v)), "median": med, "mad": float(np.median(np.abs(v - med))),
                          "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
                          "mean": float(v.mean()), "sd": float(v.std())}
        meta = {"format": FORMAT, "source": source, "min_count": min_count, "sh_sizes": list(SH_SIZES),
                "stats": stats, "dropped": dropped,
                "clustered_noise_floor": bool(groups), "sha256": _digest(values), **(extra_meta or {})}
        return cls(values, tables, meta)

    # -- io -------------------------------------------------------------------------------------
    def save(self, path: str) -> None:
        import torch
        from safetensors.torch import save_file

        tensors = {}
        for k, v in self._v.items():
            tensors[f"v.{k}"] = torch.from_numpy(np.ascontiguousarray(v))
            tensors[f"sh.{k}"] = torch.from_numpy(self._t[k].astype(np.float64))
        save_file(tensors, path, metadata={"manifest": json.dumps(self.meta, sort_keys=True)})

    @classmethod
    def load(cls, path: str, verify: bool = True) -> "ReferenceBank":
        from safetensors import safe_open

        values, tables = {}, {}
        with safe_open(path, framework="np") as f:
            meta = json.loads((f.metadata() or {}).get("manifest", "{}"))
            for name in f.keys():
                kind, key = name.split(".", 1)
                if kind == "v":
                    values[key] = f.get_tensor(name)
                elif kind == "sh":
                    tables[key] = f.get_tensor(name)
        if meta.get("format") != FORMAT:
            raise ValueError(f"{path}: not an {FORMAT} bank (format={meta.get('format')!r})")
        if verify and _digest(values) != meta.get("sha256"):
            raise ValueError(f"{path}: values do not match the manifest SHA-256")
        return cls(values, tables, meta)

    # -- access ---------------------------------------------------------------------------------
    def keys(self) -> list[str]:
        return list(self._v)

    def has(self, key: str) -> bool:
        return resolve_key(key, self._v) is not None

    def values(self, key: str) -> np.ndarray:
        return self._v[self._resolve(key)]

    def noise_table(self, key: str) -> np.ndarray:
        return self._t[self._resolve(key)]

    def band(self, key: str, lo: float = 5.0, hi: float = 95.0) -> tuple[float, float]:
        """Two-sided human band for per-item gates."""
        v = self.values(key)
        return float(np.percentile(v, lo)), float(np.percentile(v, hi))

    def as_samples(self) -> dict[str, np.ndarray]:
        return dict(self._v)

    def tables(self) -> dict[str, np.ndarray]:
        return dict(self._t)

    def _resolve(self, key: str) -> str:
        k = resolve_key(key, self._v)
        if k is None:
            raise KeyError(key)
        return k


def _digest(values: Mapping[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(values):
        h.update(k.encode())
        h.update(np.ascontiguousarray(values[k], dtype=np.float32).tobytes())
    return h.hexdigest()
