import pytest
import torch

from xsr.models.vocos import (
    VOCOS_PRESETS,
    XsrVocos,
    _build_erb_transfer_matrix,
    _hybrid_erb96_centers,
    _smooth_erb128_centers,
    warmstart_vocos_v6_from_v5,
)


def _make_v5_source() -> XsrVocos:
    torch.manual_seed(1234)
    v5 = XsrVocos(VOCOS_PRESETS["NSF_VOCOS_48K_V5"])
    with torch.no_grad():
        # Populate distinct deterministic bias values across harmonic and ERB slices.
        b = v5.head.bias
        b.copy_(torch.linspace(-1.25, 0.75, b.numel(), dtype=b.dtype))
    return v5


@pytest.mark.parametrize(
    "preset,expected_offset",
    [
        ("NSF_VOCOS_48K_V6_2_KESTREL_W1440", 0.0),
        ("NSF_VOCOS_48K_V6_2_KESTREL_W960", 0.0),
        ("NSF_VOCOS_48K_V6_2_KESTREL_W720", -0.7),
        ("NSF_VOCOS_48K_V6_2_KESTREL_W480", -1.4),
    ],
)
def test_warmstart_kestrel_erb_bias_and_subhop_symmetry(preset: str, expected_offset: float) -> None:
    v5 = _make_v5_source()
    v5_sd = v5.state_dict()
    v6 = XsrVocos(VOCOS_PRESETS[preset])

    warmstart_vocos_v6_from_v5(v6, v5_sd)

    assert v6.stft_sub_hops == 2
    sub_stride = v6.head.bias.shape[0] // v6.stft_sub_hops
    b0 = v6.head.bias[:sub_stride]
    b1 = v6.head.bias[sub_stride : 2 * sub_stride]

    # Both sub-hops must be bit-identical at step 0 (zero 100 Hz split by construction).
    assert torch.equal(b0, b1), f"{preset}: sub0 and sub1 head.bias differ at step 0"

    w0 = v6.head.weight[:sub_stride]
    w1 = v6.head.weight[sub_stride : 2 * sub_stride]
    assert torch.equal(w0, w1), f"{preset}: sub0 and sub1 head.weight differ at step 0"

    # Compute exact ERB transfer matrix used by warmstart_vocos_v6_from_v5.
    src_hb = v5.harm_bins
    src_erb = v5.head.bias[2 * src_hb : 2 * src_hb + v5.n_erb_noise]
    erb_xfer = _build_erb_transfer_matrix(
        _hybrid_erb96_centers(v6.cfg.sample_rate),
        _smooth_erb128_centers(v6.n_erb_noise, v6.cfg.sample_rate),
    ).to(device=src_erb.device, dtype=src_erb.dtype)
    expected_base = erb_xfer @ src_erb

    dst_erb = b0[2 * v6.harm_bins :]
    assert dst_erb.shape == expected_base.shape

    if expected_offset == 0.0:
        # W1440 & W960 preserve the transferred ERB bias bit-exactly with zero offset.
        assert torch.equal(dst_erb, expected_base), f"{preset}: ERB bias drifted from transferred v5 ERB slice"
    else:
        expected = expected_base + expected_offset
        assert torch.allclose(dst_erb, expected, atol=1e-6, rtol=0.0), (
            f"{preset}: expected offset {expected_offset}, max err={(dst_erb - expected).abs().max().item()}"
        )
