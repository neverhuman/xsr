"""Fail-closed 4-split data partition verification and leakage guards (RT-12).

Enforces strict disjointness across ``{train, controller_dev, model_select, locked_test}``
plus excluded cross-split text duplicates at training dataloader build time.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

REQUIRED_SPLITS = ("train", "controller_dev", "model_select", "locked_test")


def _sha256_list(items: list[str]) -> str:
    h = hashlib.sha256()
    for s in items:
        h.update((s + "\n").encode("utf-8"))
    return h.hexdigest()


def compute_manifest_sha256(payload: dict[str, Any]) -> str:
    """Recompute canonical SHA-256 over a splits_v6 payload (excluding ``manifest_sha256``)."""
    body = {k: v for k, v in payload.items() if k != "manifest_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def load_and_verify_splits(
    splits_json: str | Path,
    *,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Load ``splits_v6.json`` and fail closed on missing file, schema drift, or hash/overlap mismatch."""
    path = Path(splits_json)
    if not path.is_file():
        raise FileNotFoundError(f"RT-12 fail-closed: --splits-json not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != "xsr.splits/v6":
        raise ValueError(
            f"RT-12 fail-closed: invalid schema in {path}: expected 'xsr.splits/v6', got {payload.get('schema')!r}"
        )

    recorded_sha = payload.get("manifest_sha256")
    if not isinstance(recorded_sha, str) or len(recorded_sha) != 64:
        raise ValueError(f"RT-12 fail-closed: missing/invalid manifest_sha256 in {path}")
    actual_sha = compute_manifest_sha256(payload)
    if actual_sha != recorded_sha:
        raise ValueError(
            f"RT-12 fail-closed: manifest_sha256 mismatch in {path} "
            f"(recorded={recorded_sha}, computed={actual_sha})"
        )
    if expected_sha256 and expected_sha256.strip() and actual_sha != expected_sha256.strip():
        raise ValueError(
            f"RT-12 fail-closed: --splits-sha256 mismatch for {path} "
            f"(expected={expected_sha256.strip()}, actual={actual_sha})"
        )

    splits = payload.get("splits")
    if not isinstance(splits, dict):
        raise ValueError(f"RT-12 fail-closed: missing 'splits' dict in {path}")
    split_shas = payload.get("split_sha256") or {}
    sets: dict[str, set[str]] = {}
    for name in REQUIRED_SPLITS:
        if name not in splits or not isinstance(splits[name], list):
            raise ValueError(f"RT-12 fail-closed: missing split {name!r} in {path}")
        if name in split_shas:
            got = _sha256_list(splits[name])
            if got != split_shas[name]:
                raise ValueError(
                    f"RT-12 fail-closed: split_sha256 mismatch for {name!r} "
                    f"(recorded={split_shas[name]}, computed={got})"
                )
        sets[name] = set(splits[name])

    for i, a in enumerate(REQUIRED_SPLITS):
        for b in REQUIRED_SPLITS[i + 1 :]:
            overlap = sets[a] & sets[b]
            if overlap:
                sample = sorted(overlap)[:5]
                raise ValueError(
                    f"RT-12 fail-closed: non-empty UID overlap between {a!r} and {b!r}: "
                    f"{len(overlap)} UIDs (e.g. {sample})"
                )
    return payload


def eval_and_excluded_uids(splits_payload: dict[str, Any]) -> set[str]:
    """Return the full forbidden UID set: controller_dev ∪ model_select ∪ locked_test ∪ text-dup exclusions."""
    splits = splits_payload["splits"]
    forbidden: set[str] = (
        set(splits["controller_dev"])
        | set(splits["model_select"])
        | set(splits["locked_test"])
    )
    for row in splits_payload.get("excluded_cross_split_text_duplicates") or []:
        if isinstance(row, dict) and row.get("uid"):
            forbidden.add(str(row["uid"]))
    return forbidden


def assert_train_eval_disjoint(
    dataset_uids: Iterable[str],
    splits_payload: dict[str, Any],
    *,
    label: str = "train_dataset",
) -> None:
    """Runtime guard at dataloader build time: train UIDs must be disjoint from all eval/excluded UIDs and ⊆ splits['train']."""
    ds_set = {str(u) for u in dataset_uids}
    forbidden = eval_and_excluded_uids(splits_payload)
    leaked = ds_set & forbidden
    if leaked:
        raise AssertionError(
            f"RT-12 leakage guard FAILED for {label}: {len(leaked)} forbidden eval/duplicate UIDs "
            f"entered training dataloader (e.g. {sorted(leaked)[:5]})"
        )
    allowed = set(splits_payload["splits"]["train"])
    unknown = ds_set - allowed
    if unknown:
        raise AssertionError(
            f"RT-12 leakage guard FAILED for {label}: {len(unknown)} non-train UIDs "
            f"not present in splits['train'] (e.g. {sorted(unknown)[:5]})"
        )
