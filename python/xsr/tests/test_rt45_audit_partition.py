"""RT-45 item 3: the sentinel audit classifies bank features by what the LOSS trains."""
from __future__ import annotations

from pathlib import Path

import pytest

from xsr.hvo6 import SENTINEL_PARTITION_V6, UTTERANCE_FEATURE_SPEC_V6, sentinel_partition_sha256
from xsr.hvo6 import production_loss as pl
from xsr.hvo6.audit import AntiGoodhartSentinelAuditor

OLD_LOSS_PARTITION_SHA256 = "0c4897bb7f19cee8fa3a69c62bcfb59bb36ac378def3f1e2a7b0ee18d883575a"   # origin/main, pre RT-46
PINNED_LOSS_PARTITION_SHA256 = "5d8e7019d9c527b4765e5ffb04a166529c175024e8efa584ad99058b016e121b"   # with the F3/closure_floor active term (RT-46)
REAL_BANK = Path("/mnt/xbabe3-external/xsr/v6_studio/refbank/refbank_v6.npz")

IDS = [f for f, _ in UTTERANCE_FEATURE_SPEC_V6]
FAMS = [g for _, g in UTTERANCE_FEATURE_SPEC_V6]
ALL_ACTIVE = {t for v in SENTINEL_PARTITION_V6.values() for t in v["active"]}
ALL_SENTINEL = {t for v in SENTINEL_PARTITION_V6.values() for t in v["sentinel"]}


def test_loss_partition_hash_pinned():
    assert sentinel_partition_sha256() == PINNED_LOSS_PARTITION_SHA256
    assert sentinel_partition_sha256(pl.effective_loss_partition(0.0)) == PINNED_LOSS_PARTITION_SHA256
    # without the closure-floor guard the partition (and hash) is exactly the one on origin/main
    assert sentinel_partition_sha256(pl.effective_loss_partition(0.0, closure_floor=False)) == OLD_LOSS_PARTITION_SHA256
    assert OLD_LOSS_PARTITION_SHA256 != PINNED_LOSS_PARTITION_SHA256


def test_mapping_is_total_and_refers_to_real_loss_terms():
    assert set(pl.BANK_FEATURE_TO_LOSS_TERMS) == set(IDS)
    for fid, terms in pl.BANK_FEATURE_TO_LOSS_TERMS.items():
        for t in terms:
            assert t in ALL_ACTIVE | ALL_SENTINEL, (fid, t)


def test_effective_classes_agree_with_the_loss_partition_for_every_mapped_feature():
    eff = pl.effective_audit_partition(IDS, FAMS)
    for fid, cls in eff["classes"].items():
        terms = pl.BANK_FEATURE_TO_LOSS_TERMS[fid]
        if not terms:
            assert cls == "undriven"
        elif any(t in ALL_ACTIVE for t in terms):
            assert cls == "active", f"{fid} is driven by an active loss term but audited as {cls}"
        else:
            assert cls == "sentinel" and all(t in ALL_SENTINEL for t in terms)
    # every feature is in exactly one class of exactly its bank family
    seen = [f for fam in eff["partition"].values() for k in ("active", "sentinel", "undriven") for f in fam[k]]
    assert sorted(seen) == sorted(IDS)


def test_named_discrepancies_are_resolved():
    cls = pl.effective_audit_partition(IDS, FAMS)["classes"]
    for fid in ("F1/lpc_flatness", "F1/psht_rps_var", "F6/phase_time_coh", "F8/clock_240", "F3/onset_pre_echo_db"):
        assert cls[fid] == "active", fid                      # bank said sentinel, the loss trains them
    for fid in ("F1/cpp_db", "F1/lpc_kurtosis", "F2/air_slope_db_oct", "F2/scint", "F6/phase_freq_coh"):
        assert cls[fid] == "sentinel", fid
    for fid in ("F8/true_peak_dbfs", "F7/breath_frac", "F3/onset_rate_hz"):
        assert cls[fid] == "undriven", fid                    # no F1..F8 term drives them: own class, not sentinel


def test_classes_follow_the_partition_not_a_copy(monkeypatch):
    part = {f: {k: tuple(v) for k, v in d.items()} for f, d in SENTINEL_PARTITION_V6.items()}
    part["F2"]["sentinel"] = tuple(t for t in part["F2"]["sentinel"] if t != "F2/air/scint")
    part["F2"]["active"] = part["F2"]["active"] + ("F2/air/scint",)
    eff = pl.effective_audit_partition(IDS, FAMS, loss_partition=part)
    assert eff["classes"]["F2/scint"] == "active"


def test_unknown_feature_or_term_fails_closed():
    with pytest.raises(KeyError, match="no entry"):
        pl.effective_audit_partition(["F9/nonsense"], ["F9"])
    with pytest.raises(KeyError, match="not in the loss partition"):
        pl.effective_audit_partition(["F1/cpp_db"], ["F1"], mapping={"F1/cpp_db": ("F1/nope",)})


def test_auditor_built_from_effective_partition_never_sees_undriven_features():
    eff = pl.effective_audit_partition(IDS, FAMS)
    aud = AntiGoodhartSentinelAuditor({f: {"active": v["active"], "sentinel": v["sentinel"]} for f, v in eff["partition"].items()})
    listed = {i for v in aud.partition.values() for k in ("active", "sentinel") for i in v[k]}
    assert not (listed & {f for f, c in eff["classes"].items() if c == "undriven"})
    assert "F6/phase_time_coh" in aud.partition["F6"]["active"] and "F6/phase_freq_coh" in aud.partition["F6"]["sentinel"]


@pytest.mark.skipif(not REAL_BANK.is_file(), reason="real refbank only on some hosts")
def test_real_bank_read_only():
    bank = pl.load_refbank_v6(REAL_BANK)
    eff = pl.effective_audit_partition(bank.feature_ids, bank.families)
    stored_sentinel = set(bank.sentinel_feature_ids())
    moved = {f for f in stored_sentinel if eff["classes"][f] == "active"}
    assert {"F1/lpc_flatness", "F1/psht_rps_var", "F6/phase_time_coh", "F8/clock_240", "F3/onset_pre_echo_db"} <= moved
    assert pl.canonical_sha256(dict(bank.partition)) != pl.canonical_sha256(eff["partition"])
    # reconciliation never mutates the loaded bank
    assert set(bank.sentinel_feature_ids()) == stored_sentinel
