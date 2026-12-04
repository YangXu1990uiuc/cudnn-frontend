# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stochastically rounded NVFP4 quantization (``rounding="sr"``): the scales are the nearest-even ones, every code is one
of the two grid neighbours of its scaled value, the expectation is the scaled value, and the bytes are a function of
``(input, seed, offset)`` alone (replays, configurations, batch prefixes, CUDA-graph replays)."""

import pytest
import torch

import cudnn
from cudnn.quantize.batch_invariant.layout import unswizzle_sf
from cudnn.quantize.batch_invariant.nvfp4_api import nvfp4_quantize_rows
from cudnn.quantize.batch_invariant.nvfp4_schedule import all_valid_configs
from determinism_utils import assert_bitwise, assert_replays
from quant_reference import E2M1, adversarial_input, make_input, nvfp4_reference

LAYOUTS = ["128x4", "8x4", "linear"]
MODES = [False, True]
MODE_IDS = ["per_tensor", "per_token"]
INV_BASE = 1.0 / (448 * 6)
RNG = (0x0123456789ABCDEF, 42)


def global_scale(per_token):
    return INV_BASE if per_token else 0.37


def quantize(x, layout="linear", per_token=False, rng=RNG, rounding="sr", **kwargs):
    out = cudnn.ops.nvfp4_quantize_forward(x, global_scale(per_token), layout, per_token=per_token, rounding=rounding, rng=rng, **kwargs)
    return tuple(out)


def decode(codes):
    """Packed e2m1 bytes -> fp32 values (element ``2j`` in the low nibble)."""
    grid = torch.tensor(E2M1, device=codes.device)
    nib = torch.stack([codes & 0xF, codes >> 4], dim=-1).reshape(codes.shape[0], -1).long()
    mag = grid[nib & 7]
    return torch.where(nib >= 8, -mag, mag)


def scaled_values(x, per_token):
    """The pre-conversion values ``x * encode`` of the reference recipe, clamped to the e2m1 range."""
    m, k = x.shape
    f = lambda v: torch.tensor(v, dtype=torch.float32, device=x.device)
    blocks = x.float().reshape(m, k // 16, 16)
    _, scales, _ = nvfp4_reference(x, global_scale(per_token), per_token)
    gs = f(global_scale(per_token))
    if per_token:  # the reference's row global scale
        res = torch.clamp((f(1.0) / gs) / blocks.abs().amax((-2, -1)), max=torch.finfo(torch.float32).max)
        gs = torch.where(res != 0, res, f(1.0)).unsqueeze(-1)
    sf_d = scales.view(torch.float8_e4m3fn).float()
    inv = torch.clamp(f(1.0) / (sf_d * (f(1.0) / gs)), max=torch.finfo(torch.float32).max)
    return (blocks * inv.unsqueeze(-1)).reshape(m, k).clamp(-6.0, 6.0)


def grid_neighbours(y):
    grid = torch.tensor(E2M1, device=y.device)
    a = y.abs()
    lo = grid[(torch.searchsorted(grid, a, right=True) - 1).clamp(0, 7)]
    hi = grid[torch.searchsorted(grid, a, right=False).clamp(0, 7)]
    return torch.copysign(lo, y), torch.copysign(hi, y)


@pytest.mark.L0
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("per_token", MODES, ids=MODE_IDS)
def test_codes_bracket_the_scaled_value_and_scales_are_rn(quant_device, per_token, dtype, layout):
    m, k = 135, 1056
    x = make_input(quant_device, dtype, m, k, 11)
    sr = quantize(x, layout, per_token)
    rn = quantize(x, layout, per_token, rng=None, rounding="rn")
    assert_bitwise({"sf": sr[1]}, {"sf": rn[1]}, "scale bytes")
    if per_token:
        assert_bitwise({"pts": sr[2]}, {"pts": rn[2]}, "per-token scale")
    y = scaled_values(x, per_token)
    got = decode(sr[0].reshape(m, k // 2))
    lo, hi = grid_neighbours(y)
    assert ((got == lo) | (got == hi)).all(), "a code outside the two grid neighbours of its scaled value"
    exact = lo == hi
    assert torch.equal(got[exact], decode(rn[0].reshape(m, k // 2))[exact]), "an exactly representable value moved"
    assert (got[~exact] == hi[~exact]).any() and (got[~exact] == lo[~exact]).any()


@pytest.mark.L0
@pytest.mark.parametrize("per_token", MODES, ids=MODE_IDS)
def test_expectation_is_the_scaled_value(quant_device, per_token):
    """N independent draws of the same row (one per row index): the mean code is within 5 sigma of the scaled value."""
    n, k = 16384, 256
    row = make_input(quant_device, torch.bfloat16, 1, k, 5)
    x = row.expand(n, k).contiguous()
    got = decode(quantize(x, "linear", per_token)[0].reshape(n, k // 2))
    y = scaled_values(row, per_token)[0]
    lo, hi = grid_neighbours(y)
    p = torch.where(hi != lo, (y - lo) / (hi - lo), torch.zeros_like(y))
    sigma = (hi - lo).abs() * torch.sqrt(p * (1 - p) / n)
    err = (got.mean(0) - y).abs()
    assert (err <= 5 * sigma + 1e-6).all(), f"max err/sigma {(err / sigma.clamp(min=1e-12)).max().item():.2f}"
    # the nearest-even codes of the same row are biased by up to half a step; the draws are not
    rn = decode(quantize(row, "linear", per_token, rng=None, rounding="rn")[0].reshape(1, k // 2))[0]
    assert (rn - y).abs().mean() > 10 * err.mean()


@pytest.mark.L0
@pytest.mark.parametrize("per_token", MODES, ids=MODE_IDS)
def test_bits_are_a_function_of_seed_and_offset(quant_device, per_token):
    m, k = 135, 1056
    x = make_input(quant_device, torch.bfloat16, m, k, 7)
    base = assert_replays(lambda: {"codes": quantize(x, "128x4", per_token)[0]})
    as_tensor = torch.tensor(list(RNG), dtype=torch.int64, device=quant_device)
    assert_bitwise({"codes": quantize(x, "128x4", per_token, rng=as_tensor)[0]}, base, "rng tensor form")
    for rng in ((RNG[0] + 1, RNG[1]), (RNG[0], RNG[1] + 1), (RNG[0], RNG[1] + (1 << 32))):
        assert not torch.equal(quantize(x, "128x4", per_token, rng=rng)[0], base["codes"]), rng


@pytest.mark.L0
@pytest.mark.parametrize("per_token", MODES, ids=MODE_IDS)
def test_configurations_layouts_and_batch_prefixes_agree(quant_device, per_token):
    m, k = 300, 4096
    x = make_input(quant_device, torch.bfloat16, m, k, 3)
    want = quantize(x, "linear", per_token)[0]
    for cfg in all_valid_configs(k, 2, per_token):
        layout = "128x4" if cfg.mode == "tile" else "linear"
        got = nvfp4_quantize_rows(x, global_scale(per_token), layout, per_token=per_token, config=cfg, rounding="sr", rng=RNG)[0]
        assert_bitwise({"codes": got}, {"codes": want}, cfg.describe())
    for layout in ("128x4", "8x4"):
        assert_bitwise({"codes": quantize(x, layout, per_token)[0]}, {"codes": want}, layout)
    for prefix in (1, 129, 257):
        assert_bitwise({"codes": quantize(x[:prefix], "linear", per_token)[0]}, {"codes": want[:prefix]}, f"prefix {prefix}")


@pytest.mark.L0
def test_boundary_inputs(quant_device):
    m, k = 64, 512
    x = adversarial_input(quant_device, torch.bfloat16, m, k, 13)
    sr = quantize(x)
    rn = quantize(x, rng=None, rounding="rn")
    assert_bitwise({"sf": sr[1]}, {"sf": rn[1]}, "scale bytes")
    y = scaled_values(x, False)
    lo, hi = grid_neighbours(y)
    got = decode(sr[0].reshape(m, k // 2))
    assert ((got == lo) | (got == hi)).all()


@pytest.mark.L0
def test_cuda_graph_replays_read_the_rng_tensor(quant_device):
    m, k = 64, 512
    x = make_input(quant_device, torch.bfloat16, m, k, 9)
    rng = torch.tensor([RNG[0], 0], dtype=torch.int64, device=quant_device)
    quantize(x, rng=rng)  # compile outside the capture
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = quantize(x, rng=rng)
    for offset in (5, 6):
        rng[1] = offset
        g.replay()
        assert_bitwise({"codes": out[0]}, {"codes": quantize(x, rng=(RNG[0], offset))[0]}, f"offset {offset}")


@pytest.mark.L0
def test_rounding_arguments_are_checked(quant_device):
    x = make_input(quant_device, torch.bfloat16, 4, 64, 1)
    with pytest.raises(ValueError, match="rounding"):
        quantize(x, rounding="rz")
    with pytest.raises(ValueError, match="rng"):
        quantize(x, rng=None)
    with pytest.raises(ValueError, match="rng"):
        quantize(x, rounding="rn")
