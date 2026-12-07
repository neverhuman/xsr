"""Exact JSR-mirror Chunked & Multirate (25 <-> 12.5 Hz) RoPE Conformer building blocks.

Directly mirrors `/home/ubuntu/jsr/python/ultra/train/model.py` so the pure-Rust `xsr-engine`
executes the exact same per-row centered INT8 GEMM, RoPE GQA attention, causal GLU depthwise
convolution, fused add_norm, and multirate pair/restore operations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class ConformerConfig:
    d_model: int = 384
    n_heads: int = 6
    kv_heads: int = 2         # GQA (0 -> MHA)
    ffn_mult: int = 4
    ffn_act: str = "silu"     # "silu" | "relu2"
    conv_kernel: int = 15
    chunk: int = 4            # 25 Hz frames per chunk (4 = 160 ms; 0 = full utterance)
    left_context: int = 128   # 25 Hz frames of attention history (128 = 5.12 s)
    dropout: float = 0.1
    norm_affine: bool = True
    qk_rmsnorm: bool = False
    layer_scale_init: float = 0.1
    family: str = "multirate"  # "dense" | "multirate"
    n_blocks: int = 8          # used when family == "dense"
    lower_blocks: int = 2      # 25 Hz
    middle_blocks: int = 6     # 12.5 Hz
    final_blocks: int = 2      # 25 Hz
    d_spk: int = 0             # >0 enables lightweight utterance-level speaker FiLM

    def to_dict(self) -> dict:
        return asdict(self)


def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def activation_balancer_loss(
    x: torch.Tensor, min_rms: float = 0.25, max_rms: float = 4.0
) -> torch.Tensor:
    """JSR channel RMS/mean balancer (train-only, 0 inference ops; keeps INT8 quantization crisp)."""
    xf = x.float()
    rms = xf.pow(2).mean(dim=(0, 1)).add(1e-6).sqrt()
    mean = xf.mean(dim=(0, 1)).abs()
    hi = F.relu(rms - max_rms).pow(2).mean()
    lo = F.relu(min_rms - rms).pow(2).mean()
    m = F.relu(mean - 0.5).pow(2).mean()
    return hi + lo + 0.1 * m


def chunk_mask(t: int, chunk: int | tuple[int, ...], left: int, device=None) -> torch.Tensor:
    """Mask attention to the current chunk and its configured left context."""
    if isinstance(chunk, int) and chunk <= 0:
        return torch.ones((t, t), dtype=torch.bool, device=device)
    pos = torch.arange(t, device=device)
    if isinstance(chunk, int):
        starts = (pos // chunk) * chunk
        ends = starts + chunk
    else:
        sizes = torch.tensor(chunk, device=device, dtype=torch.long)
        bounds = sizes.cumsum(0)
        idx = torch.searchsorted(bounds, pos, right=True).clamp(max=len(chunk) - 1)
        widths = sizes[idx]
        base = bounds[idx] - widths
        starts = base + ((pos - base) // widths) * widths
        ends = starts + widths
    return (pos[None, :] < ends[:, None]) & (pos[None, :] >= starts[:, None] - left)


def rope_tables(t: int, dim: int, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Double-precision rotary angle tables rounded to `dtype` (MPS-safe via CPU f64)."""
    calc_dev = torch.device("cpu") if (isinstance(device, torch.device) and device.type == "mps") else device
    inv = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, device=calc_dev, dtype=torch.float64) / dim))
    ang = torch.arange(t, device=calc_dev, dtype=torch.float64)[:, None] * inv[None]
    return ang.cos().to(device=device, dtype=dtype), ang.sin().to(device=device, dtype=dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class FeedForward(nn.Module):
    def __init__(self, d: int, mult: int, p: float, act: str = "silu", norm_affine: bool = True):
        super().__init__()
        if act not in ("silu", "relu2"):
            raise ValueError(f"unknown ffn_act {act}")
        self.act = act
        self.norm = nn.LayerNorm(d, elementwise_affine=norm_affine)
        self.w1 = nn.Linear(d, d * mult)
        self.w2 = nn.Linear(d * mult, d)
        self.drop = nn.Dropout(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.w1(self.norm(x))
        h = F.silu(h) if self.act == "silu" else F.relu(h).square()
        return self.drop(self.w2(self.drop(h)))


class ChunkAttention(nn.Module):
    def __init__(
        self,
        d: int,
        heads: int,
        p: float,
        kv_heads: int = 0,
        qk_rmsnorm: bool = False,
        norm_affine: bool = True,
    ):
        super().__init__()
        if d % heads:
            raise ValueError(f"d_model {d} not divisible by heads {heads}")
        kvh = heads if kv_heads <= 0 else kv_heads
        if heads % kvh:
            raise ValueError(f"n_heads {heads} not divisible by kv_heads {kvh}")
        self.h, self.kvh, self.dh = heads, kvh, d // heads
        self.qk_rmsnorm = qk_rmsnorm
        self.norm = nn.LayerNorm(d, elementwise_affine=norm_affine)
        self.qkv = nn.Linear(d, (heads + 2 * kvh) * self.dh)
        if qk_rmsnorm:
            self.q_scale = nn.Parameter(torch.ones(1, heads, 1, self.dh))
            self.k_scale = nn.Parameter(torch.ones(1, kvh, 1, self.dh))
        self.out = nn.Linear(d, d)
        self.p = p
        self.drop = nn.Dropout(p)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        b, t, d = x.shape
        proj = self.qkv(self.norm(x))
        if self.kvh == self.h:
            q, k, v = proj.view(b, t, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        else:
            q_dim, kv_dim = self.h * self.dh, self.kvh * self.dh
            q, k, v = proj.split((q_dim, kv_dim, kv_dim), dim=-1)
            q = q.view(b, t, self.h, self.dh).transpose(1, 2)
            k = k.view(b, t, self.kvh, self.dh).transpose(1, 2)
            v = v.view(b, t, self.kvh, self.dh).transpose(1, 2)
        if self.qk_rmsnorm:
            q = _rms_norm(q) * self.q_scale.to(q.dtype)
            k = _rms_norm(k) * self.k_scale.to(k.dtype)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.kvh != self.h:
            rep = self.h // self.kvh
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=(self.p if (self.training and q.device.type != "mps") else 0.0),
        )
        return self.drop(self.out(y.transpose(1, 2).reshape(b, t, d)))


class CausalConvModule(nn.Module):
    def __init__(self, d: int, kernel: int, p: float, norm_affine: bool = True):
        super().__init__()
        self.norm = nn.LayerNorm(d, elementwise_affine=norm_affine)
        self.pw1 = nn.Linear(d, 2 * d)
        self.dw = nn.Conv1d(d, d, kernel, groups=d)
        self.k = kernel
        self.dnorm = nn.LayerNorm(d)
        self.pw2 = nn.Linear(d, d)
        self.drop = nn.Dropout(p)

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        y = F.glu(self.pw1(self.norm(x)), dim=-1)
        y = y.masked_fill(pad[..., None], 0.0)
        y = self.dw(F.pad(y.transpose(1, 2), (self.k - 1, 0))).transpose(1, 2)
        return self.drop(self.pw2(F.silu(self.dnorm(y))))


class ConformerBlock(nn.Module):
    """Exact JSR Macaron ConformerBlock with optional LayerScale (folded into weights at export)."""

    def __init__(self, c: ConformerConfig):
        super().__init__()
        self.ff1 = FeedForward(c.d_model, c.ffn_mult, c.dropout, c.ffn_act, c.norm_affine)
        self.att = ChunkAttention(
            c.d_model, c.n_heads, c.dropout, c.kv_heads, c.qk_rmsnorm, c.norm_affine
        )
        self.conv = CausalConvModule(c.d_model, c.conv_kernel, c.dropout, c.norm_affine)
        self.ff2 = FeedForward(c.d_model, c.ffn_mult, c.dropout, c.ffn_act, c.norm_affine)
        self.has_ls = c.layer_scale_init > 0.0
        if self.has_ls:
            v = c.layer_scale_init
            self.ls_ff1 = nn.Parameter(torch.full((c.d_model,), v))
            self.ls_att = nn.Parameter(torch.full((c.d_model,), v))
            self.ls_conv = nn.Parameter(torch.full((c.d_model,), v))
            self.ls_ff2 = nn.Parameter(torch.full((c.d_model,), v))

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        pad: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        if self.has_ls:
            x = x + (0.5 * self.ls_ff1.to(x.dtype)) * self.ff1(x)
            x = x + self.ls_att.to(x.dtype) * self.att(x, mask, cos, sin)
            x = x + self.ls_conv.to(x.dtype) * self.conv(x, pad)
            x = x + (0.5 * self.ls_ff2.to(x.dtype)) * self.ff2(x)
        else:
            x = x + 0.5 * self.ff1(x)
            x = x + self.att(x, mask, cos, sin)
            x = x + self.conv(x, pad)
            x = x + 0.5 * self.ff2(x)
        return x


class ConformerTrunk(nn.Module):
    """JSR Dense or Multirate (25 <-> 12.5 Hz) Conformer trunk with optional speaker FiLM."""

    def __init__(self, c: ConformerConfig):
        super().__init__()
        self.cfg = c
        if c.d_spk > 0:
            self.spk_film = nn.Linear(c.d_spk, 2 * c.d_model)
            nn.init.zeros_(self.spk_film.weight)
            nn.init.zeros_(self.spk_film.bias)
        else:
            self.spk_film = None

        if c.family == "dense":
            self.blocks = nn.ModuleList(ConformerBlock(c) for _ in range(c.n_blocks))
        elif c.family == "multirate":
            if (c.chunk > 0 and c.chunk % 2 != 0) or (c.left_context % 2 != 0):
                raise ValueError("multirate requires even chunk (or 0) and even left_context")
            self.blocks = nn.ModuleList(ConformerBlock(c) for _ in range(c.lower_blocks))
            self.pair = nn.Linear(2 * c.d_model, c.d_model)
            self.mid_blocks = nn.ModuleList(ConformerBlock(c) for _ in range(c.middle_blocks))
            self.restore = nn.Linear(c.d_model, 2 * c.d_model)
            self.final_blocks = nn.ModuleList(ConformerBlock(c) for _ in range(c.final_blocks))
        else:
            raise ValueError(f"unknown family {c.family}")
        self.final_norm = nn.LayerNorm(c.d_model)

    def _ctx(self, lens: torch.Tensor, t: int, chunk: int | tuple[int, ...], left: int, dtype, device):
        pad = torch.arange(t, device=device)[None] >= lens[:, None]
        mask = chunk_mask(t, chunk, left, device)
        mask = (mask[None] & ~pad[:, None, :]) | torch.eye(t, dtype=torch.bool, device=device)[None]
        cos, sin = rope_tables(t, self.cfg.d_model // self.cfg.n_heads, device, dtype)
        return mask[:, None], pad, cos, sin

    def forward(
        self,
        x: torch.Tensor,
        lens: torch.Tensor,
        spk: torch.Tensor | None = None,
        chunk: int | tuple[int, ...] | None = None,
        return_balancer: bool = False,
    ):
        c = self.cfg
        chunk = c.chunk if chunk is None else chunk
        if isinstance(chunk, tuple) and (not chunk or any(n <= 0 for n in chunk)):
            raise ValueError("adaptive chunk schedule requires positive steps")
        if self.spk_film is not None and spk is not None:
            gb = self.spk_film(spk).unsqueeze(1).to(x.dtype)
            gamma, beta = gb.chunk(2, dim=-1)
            x = x * (1.0 + gamma) + beta

        b, t, d = x.shape
        mask, pad, cos, sin = self._ctx(lens, t, chunk, c.left_context, x.dtype, x.device)
        for blk in self.blocks:
            x = blk(x, mask, pad, cos, sin)
        bal = [activation_balancer_loss(x)] if return_balancer else []

        if c.family == "multirate":
            if any(n % 2 for n in (chunk if isinstance(chunk, tuple) else (chunk,))):
                raise ValueError(f"multirate requires even chunk (got {chunk})")
            skip = x
            xm = x.masked_fill(pad[..., None], 0.0)
            if t % 2:
                xm = F.pad(xm, (0, 0, 0, 1))
            m = self.pair(xm.reshape(b, -1, 2 * d))
            m_lens = torch.div(lens + 1, 2, rounding_mode="floor")
            c2 = tuple(n // 2 for n in chunk) if isinstance(chunk, tuple) else chunk // 2
            mm, mp, mc, ms = self._ctx(m_lens, m.shape[1], c2, c.left_context // 2, m.dtype, m.device)
            for blk in self.mid_blocks:
                m = blk(m, mm, mp, mc, ms)
            if return_balancer:
                bal.append(activation_balancer_loss(m))
            x = self.restore(m).reshape(b, -1, d)[:, :t] + skip
            for blk in self.final_blocks:
                x = blk(x, mask, pad, cos, sin)
            if return_balancer:
                bal.append(activation_balancer_loss(x))

        out = self.final_norm(x)
        if return_balancer:
            return out, torch.stack(bal).mean()
        return out
