"""hvo6 content protection: complete-span lexical CTC + context-validated phone/stress lattice CTC.

Spec: Objective Engineering Spec Sec. 9.1 and 13.4 ("Frozen recognizer", "Complete-span CTC").

* The recognizer is frozen (``eval()``, ``requires_grad_(False)`` on every weight) while
  autograd stays **enabled** on the generated waveform input -- never ``no_grad`` /
  ``inference_mode`` on the generated branch.
* 48 kHz -> 16 kHz resampling is a differentiable, linear-phase, Kaiser-windowed sinc
  polyphase filter whose group delay is compensated exactly (output sample ``n`` is centred
  on input sample ``n * down / up``).
* Every target is checked for CTC length feasibility ``T >= |u| + #repeats`` *before* the
  loss.  ``zero_infinity`` is never used; infeasible, empty, capped, truncated and nonfinite
  items are excluded explicitly and counted.
* The phone loss is ``-(1/Z_x) log sum_{a in A(x)} P_CTC(a | y)`` over a deduplicated set
  of acceptable, context-validated pronunciations (logsumexp, never a union of heteronym
  senses).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

CONTENT_VERSION = "hvo6-content-1.0"


# ======================================================================================
# Differentiable, delay-accounted, anti-aliased resampling
# ======================================================================================
def _kaiser_sinc_kernel(up: int, down: int, zeros: int = 24, rolloff: float = 0.945, beta: float = 8.6,
                        dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Linear-phase low-pass at the up-sampled rate (odd length, centred, DC gain = up)."""
    cutoff = rolloff * 0.5 / max(up, down)  # cycles / sample at the up-sampled rate
    half = int(math.ceil(zeros / (2.0 * cutoff)))
    n = torch.arange(-half, half + 1, dtype=dtype)
    h = 2.0 * cutoff * torch.special.sinc(2.0 * cutoff * n)
    w = torch.special.i0(beta * torch.sqrt(torch.clamp(1.0 - (n / half) ** 2, min=0.0))) / torch.special.i0(
        torch.tensor(beta, dtype=dtype))
    h = h * w
    h = h / h.sum() * up
    return h


class DifferentiableResampler(nn.Module):
    """Rational-ratio polyphase resampler; zero net delay; fully differentiable."""

    def __init__(self, orig_sr: int = 48_000, new_sr: int = 16_000, zeros: int = 24, rolloff: float = 0.945):
        super().__init__()
        g = math.gcd(orig_sr, new_sr)
        self.orig_sr, self.new_sr = orig_sr, new_sr
        self.up, self.down = new_sr // g, orig_sr // g
        k = _kaiser_sinc_kernel(self.up, self.down, zeros, rolloff).to(torch.float32)
        self.register_buffer("kernel", k.view(1, 1, -1), persistent=False)
        self.half = (k.numel() - 1) // 2

    @property
    def delay_samples_out(self) -> float:
        return 0.0  # linear-phase kernel centred by symmetric padding

    def output_length(self, n_in: int | torch.Tensor) -> Any:
        if isinstance(n_in, torch.Tensor):
            return torch.div(n_in * self.up + self.down - 1, self.down, rounding_mode="floor")
        return (n_in * self.up + self.down - 1) // self.down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze = x.dim() == 1
        if squeeze:
            x = x.unsqueeze(0)
        B, T = x.shape
        y = x.unsqueeze(1)
        if self.up > 1:
            z = y.new_zeros(B, 1, T * self.up)
            z[..., :: self.up] = y
            y = z
        k = self.kernel.to(dtype=y.dtype, device=y.device)
        y = F.pad(y, (self.half, self.half))
        y = F.conv1d(y, k, stride=self.down)
        n_out = self.output_length(T)
        y = y[:, 0, :n_out]
        return y[0] if squeeze else y


# ======================================================================================
# Frozen recognizer wrapper
# ======================================================================================
class FrozenRecognizer(nn.Module):
    """Wrap a recognizer: weights frozen, generated-input Jacobian kept.

    ``module(wave_16k[B, T], lengths[B]) -> (logits[B, T', V], out_lengths[B])``.
    """

    def __init__(self, module: nn.Module, *, blank: int = 0, name: str = "recognizer"):
        super().__init__()
        self.module = module
        self.blank = blank
        self.name = name
        self.module.eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True) -> "FrozenRecognizer":  # noqa: D401 - stays in eval forever
        super().train(False)
        self.module.eval()
        return self

    def forward(self, wave: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if torch.is_inference_mode_enabled():
            raise RuntimeError("generated content branch must not run under torch.inference_mode()")
        assert not any(p.requires_grad for p in self.module.parameters()), "recognizer weights must stay frozen"
        with torch.enable_grad():
            logits, out_len = self.module(wave, lengths)
        logits = logits if logits.dtype == torch.float64 else logits.float()
        return F.log_softmax(logits, dim=-1), out_len.to(torch.long)


# ======================================================================================
# Feasibility and counters
# ======================================================================================
def ctc_min_frames(target: Sequence[int]) -> int:
    """Minimum CTC frames: |u| + number of adjacent repeats (each needs a separating blank)."""
    u = list(target)
    return len(u) + sum(1 for i in range(1, len(u)) if u[i] == u[i - 1])


@dataclass
class CoverageCounters:
    total: int = 0
    scored: int = 0
    empty_target: int = 0
    infeasible: int = 0
    capped: int = 0
    truncated: int = 0
    nonfinite: int = 0
    alternatives_total: int = 0
    alternatives_infeasible: int = 0
    alternatives_duplicate: int = 0

    @property
    def coverage(self) -> float:
        return self.scored / self.total if self.total else 0.0

    @property
    def skipped(self) -> int:
        return self.total - self.scored

    def as_dict(self) -> dict[str, float]:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d["coverage"] = self.coverage
        d["skipped"] = self.skipped
        return d


@dataclass
class ContentLossResult:
    lexical: torch.Tensor
    phone: torch.Tensor | None
    lexical_items: torch.Tensor  # per-item normalized NLL (nan where excluded)
    phone_items: torch.Tensor | None
    lexical_counters: CoverageCounters
    phone_counters: CoverageCounters | None
    lexical_mask: torch.Tensor
    phone_mask: torch.Tensor | None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def total(self) -> torch.Tensor:
        return self.lexical if self.phone is None else self.lexical + self.phone


def ctc_sequence_log_prob(log_probs_btv: torch.Tensor, in_len: torch.Tensor, targets: Sequence[Sequence[int]],
                          blank: int = 0) -> torch.Tensor:
    """log P_CTC(target | log_probs) per item (``zero_infinity=False``; -inf if infeasible)."""
    lp = log_probs_btv.transpose(0, 1)  # (T, B, V)
    tl = torch.tensor([len(t) for t in targets], dtype=torch.long, device=lp.device)
    flat = torch.tensor([x for t in targets for x in t], dtype=torch.long, device=lp.device)
    nll = F.ctc_loss(lp, flat, in_len.to(lp.device), tl, blank=blank, reduction="none", zero_infinity=False)
    return -nll


# ======================================================================================
# Pronunciation lattices
# ======================================================================================
@dataclass(frozen=True)
class PronunciationEntry:
    phones: tuple[str, ...]
    sense: str | None = None  # heteronym sense (e.g. "verb", "noun", "present", "past")


class PronunciationLatticeBuilder:
    """Builds A(x): the finite, context-validated set of acceptable phone sequences.

    * Heteronyms: only the pronunciations of the **context-resolved sense** are admitted;
      an unresolved heteronym raises (never a union of incompatible senses).
    * Semiotic tokens (numbers, units, dates...): an explicit list of approved spoken
      readings per semiotic class (e.g. a year reading of "1984" excludes the cardinal).
    * Stress: when ``require_stress`` every vowel phone must carry a 0/1/2 stress digit.
    * The Cartesian product is deduplicated; exceeding ``max_alternatives`` raises rather
      than silently truncating.
    """

    VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}

    def __init__(self, lexicon: Mapping[str, Sequence[PronunciationEntry]], phone_vocab: Mapping[str, int], *,
                 semiotic_readings: Mapping[tuple[str, str], Sequence[Sequence[str]]] | None = None,
                 require_stress: bool = True, max_alternatives: int = 64):
        self.lexicon = {k.lower(): list(v) for k, v in lexicon.items()}
        self.vocab = dict(phone_vocab)
        self.semiotic = {(k[0], k[1]): [list(r) for r in v] for k, v in (semiotic_readings or {}).items()}
        self.require_stress = require_stress
        self.max_alternatives = max_alternatives

    def _check_stress(self, phones: Sequence[str]) -> None:
        if not self.require_stress:
            return
        for p in phones:
            base = p.rstrip("012")
            if base in self.VOWELS and base == p:
                raise ValueError(f"phone {p!r} lacks lexical stress; the phone alphabet must encode stress")

    def word_alternatives(self, word: str, sense: str | None = None) -> list[tuple[str, ...]]:
        entries = self.lexicon.get(word.lower())
        if not entries:
            raise KeyError(f"no validated pronunciation for {word!r}")
        senses = {e.sense for e in entries if e.sense is not None}
        if senses:
            if sense is None:
                raise ValueError(f"heteronym {word!r} needs a context-resolved sense from {sorted(senses)}")
            if sense not in senses:
                raise ValueError(f"sense {sense!r} not valid for {word!r}")
            entries = [e for e in entries if e.sense == sense]
        out = []
        for e in entries:
            self._check_stress(e.phones)
            out.append(tuple(e.phones))
        return out

    def token_alternatives(self, token: str, *, sense: str | None = None, semiotic_class: str | None = None) -> list[tuple[str, ...]]:
        """Phone alternatives for one written token (a word or a semiotic token)."""
        if semiotic_class is not None:
            readings = self.semiotic.get((token, semiotic_class))
            if not readings:
                raise KeyError(f"no approved {semiotic_class!r} reading for {token!r}")
            alts: list[tuple[str, ...]] = []
            for reading in readings:
                per_word = [self.word_alternatives(w) for w in reading]
                for combo in itertools.product(*per_word):
                    alts.append(tuple(p for part in combo for p in part))
                    if len(alts) > self.max_alternatives:
                        raise ValueError("semiotic lattice exceeds max_alternatives")
            return alts
        return self.word_alternatives(token, sense)

    def build(self, tokens: Sequence[Mapping[str, Any] | str]) -> list[list[int]]:
        """tokens: ``"word"`` or ``{"text": ..., "sense": ..., "semiotic_class": ...}``."""
        per_token = []
        for t in tokens:
            if isinstance(t, str):
                per_token.append(self.token_alternatives(t))
            else:
                per_token.append(self.token_alternatives(t["text"], sense=t.get("sense"),
                                                          semiotic_class=t.get("semiotic_class")))
        n = 1
        for alts in per_token:
            n *= len(set(alts))
            if n > self.max_alternatives:
                raise ValueError(f"lattice has {n} > {self.max_alternatives} alternatives; refine context")
        seen: dict[tuple[int, ...], None] = {}
        for combo in itertools.product(*[list(dict.fromkeys(a)) for a in per_token]):
            phones = [p for part in combo for p in part]
            seq = tuple(self.vocab[p] for p in phones)
            seen.setdefault(seq, None)
        return [list(s) for s in seen]


def dedupe_alternatives(alts: Sequence[Sequence[int]]) -> tuple[list[list[int]], int]:
    seen: dict[tuple[int, ...], None] = {}
    for a in alts:
        seen.setdefault(tuple(int(x) for x in a), None)
    return [list(s) for s in seen], len(alts) - len(seen)


# ======================================================================================
# Complete-span lattice CTC loss
# ======================================================================================
class CompleteSpanLatticeCTCLoss(nn.Module):
    """Lexical CTC + phone/stress lattice CTC on complete spans of the generated waveform."""

    def __init__(self, lexical_recognizer: nn.Module, phone_recognizer: nn.Module | None = None, *,
                 input_sr: int = 48_000, recognizer_sr: int = 16_000, blank: int = 0, phone_blank: int | None = None):
        super().__init__()
        self.lex = lexical_recognizer if isinstance(lexical_recognizer, FrozenRecognizer) else FrozenRecognizer(lexical_recognizer, blank=blank)
        self.phone = None
        if phone_recognizer is not None:
            self.phone = phone_recognizer if isinstance(phone_recognizer, FrozenRecognizer) else FrozenRecognizer(
                phone_recognizer, blank=blank if phone_blank is None else phone_blank)
        self.resampler = DifferentiableResampler(input_sr, recognizer_sr) if input_sr != recognizer_sr else None
        self.blank = blank
        self.phone_blank = blank if phone_blank is None else phone_blank
        self.cumulative = {"lexical": CoverageCounters(), "phone": CoverageCounters()}

    def _to_rec(self, wave: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.resampler is None:
            return wave, lengths
        return self.resampler(wave), self.resampler.output_length(lengths)

    @staticmethod
    def _accumulate(dst: CoverageCounters, src: CoverageCounters) -> None:
        for k in src.__dataclass_fields__:
            setattr(dst, k, getattr(dst, k) + getattr(src, k))

    def _base_status(self, i: int, capped: torch.Tensor | None, complete: torch.Tensor | None, c: CoverageCounters) -> bool:
        if capped is not None and bool(capped[i]):
            c.capped += 1
            return False
        if complete is not None and not bool(complete[i]):
            c.truncated += 1
            return False
        return True

    def lexical_loss(self, log_probs: torch.Tensor, out_len: torch.Tensor, targets: Sequence[Sequence[int]],
                     capped: torch.Tensor | None = None, complete: torch.Tensor | None = None
                     ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, CoverageCounters]:
        B = log_probs.shape[0]
        c = CoverageCounters(total=B)
        keep: list[int] = []
        for i, u in enumerate(targets):
            if not self._base_status(i, capped, complete, c):
                continue
            if len(u) == 0:
                c.empty_target += 1  # handled by a separate boundary/silence route
                continue
            if int(out_len[i]) < ctc_min_frames(u):
                c.infeasible += 1
                continue
            keep.append(i)
        items = log_probs.new_full((B,), float("nan"))
        mask = torch.zeros(B, dtype=torch.bool)
        if keep:
            lp = ctc_sequence_log_prob(log_probs[keep], out_len[keep], [targets[i] for i in keep], self.blank)
            nll = -lp / torch.tensor([len(targets[i]) for i in keep], dtype=lp.dtype, device=lp.device)
            finite = torch.isfinite(nll)
            c.nonfinite += int((~finite).sum())
            good = [k for k, f in zip(keep, finite.tolist()) if f]
            if good:
                gi = torch.tensor([j for j, f in enumerate(finite.tolist()) if f], device=nll.device)
                sel = nll.index_select(0, gi)
                items = items.index_put((torch.tensor(good, device=items.device),), sel)
                mask[good] = True
                c.scored = len(good)
                return sel.mean(), items, mask, c
        return log_probs.sum() * 0.0, items, mask, c

    def lattice_loss(self, log_probs: torch.Tensor, out_len: torch.Tensor, lattices: Sequence[Sequence[Sequence[int]]],
                     capped: torch.Tensor | None = None, complete: torch.Tensor | None = None,
                     z_scale: Sequence[float] | None = None,
                     ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, CoverageCounters]:
        """``-(1/Z_x) logsumexp_a log P_CTC(a)`` per item; infeasible alternatives have P=0."""
        B = log_probs.shape[0]
        c = CoverageCounters(total=B)
        items_list: list[torch.Tensor] = []
        good: list[int] = []
        for i, alts_raw in enumerate(lattices):
            if not self._base_status(i, capped, complete, c):
                continue
            alts, dup = dedupe_alternatives([a for a in alts_raw if len(a) > 0])
            c.alternatives_total += len(alts_raw)
            c.alternatives_duplicate += dup
            if not alts:
                c.empty_target += 1
                continue
            T = int(out_len[i])
            feasible = [a for a in alts if T >= ctc_min_frames(a)]
            c.alternatives_infeasible += len(alts) - len(feasible)
            if not feasible:
                c.infeasible += 1
                continue
            lp_i = log_probs[i : i + 1].expand(len(feasible), -1, -1)
            ln_i = out_len[i : i + 1].expand(len(feasible))
            lpa = ctc_sequence_log_prob(lp_i, ln_i, feasible, self.phone_blank)
            # Z_x: fixed target-length scale (canonical = first listed alternative).
            Z = float(z_scale[i]) if z_scale is not None else float(len(alts[0]))
            nll = -torch.logsumexp(lpa, dim=0) / Z
            if not bool(torch.isfinite(nll)):
                c.nonfinite += 1
                continue
            items_list.append(nll)
            good.append(i)
        items = log_probs.new_full((B,), float("nan"))
        mask = torch.zeros(B, dtype=torch.bool)
        if good:
            stacked = torch.stack(items_list)
            items = items.index_put((torch.tensor(good, device=items.device),), stacked)
            mask[good] = True
            c.scored = len(good)
            return stacked.mean(), items, mask, c
        return log_probs.sum() * 0.0, items, mask, c

    def forward(self, wave: torch.Tensor, wave_lengths: torch.Tensor, lexical_targets: Sequence[Sequence[int]], *,
                phone_lattices: Sequence[Sequence[Sequence[int]]] | None = None,
                capped: torch.Tensor | None = None, complete_span: torch.Tensor | None = None,
                phone_z: Sequence[float] | None = None) -> ContentLossResult:
        if not wave.requires_grad:
            # Still computed (for evaluation), but flagged: no generator gradient possible.
            details = {"warning": "generated waveform does not require grad"}
        else:
            details = {}
        x, xl = self._to_rec(wave, wave_lengths)
        lp, ol = self.lex(x, xl)
        lex, lex_items, lex_mask, lc = self.lexical_loss(lp, ol, lexical_targets, capped, complete_span)
        self._accumulate(self.cumulative["lexical"], lc)
        ph = ph_items = ph_mask = pc = None
        if phone_lattices is not None:
            if self.phone is None:
                raise ValueError("phone lattices supplied without a validated phone recognizer")
            plp, pol = self.phone(x, xl)
            ph, ph_items, ph_mask, pc = self.lattice_loss(plp, pol, phone_lattices, capped, complete_span, phone_z)
            self._accumulate(self.cumulative["phone"], pc)
        details["lexical_counters"] = lc.as_dict()
        if pc is not None:
            details["phone_counters"] = pc.as_dict()
        return ContentLossResult(lex, ph, lex_items, ph_items, lc, pc, lex_mask, ph_mask, details)


__all__ = [
    "CONTENT_VERSION", "DifferentiableResampler", "FrozenRecognizer", "ctc_min_frames", "CoverageCounters",
    "ContentLossResult", "ctc_sequence_log_prob", "PronunciationEntry", "PronunciationLatticeBuilder",
    "dedupe_alternatives", "CompleteSpanLatticeCTCLoss",
]
