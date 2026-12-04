# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stochastic rounding (``rounding="sr"``) for the quantizers: the random bits and the converts that consume them.

Contract. The random bits of an element depend only on ``(seed, offset, row, column)``, never on the configuration, the
batch or the launch, so a stochastically rounded row is as batch invariant as a nearest-even one and a call is
bitwise reproducible given ``(seed, offset)``. They come from Philox4x32-10 (Salmon et al., SC'11; the cuRAND / Random123
generator) with

    key     = (seed mod 2^32, seed >> 32)
    counter = (column // 16, row, offset mod 2^32, offset >> 32)

One call yields four 32-bit words; word ``q`` is the ``rbits`` operand of the ``cvt.rs`` converting the four elements
``16 * (column // 16) + 4q .. +3`` of the row. ``rows < 2^32``.

The converts are the hardware ``cvt.rs.satfinite.{e2m1x4,e4m3x4,e5m2x4}.f32`` (compute capability 10.x; PTX lists the
first operand in the highest field, so the calls below pass the elements high to low). Each element of one
convert is rounded away from zero with probability equal to its distance from the lower code (measured, every
form; the decisions of one word's elements are uncorrelated). The scales are not rounded stochastically: they follow
the nearest-even chain of the nearest-even class, so only the element codes differ between the two modes.
"""

from __future__ import annotations

import cutlass
from cutlass import Float32, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

ROUNDINGS = ("rn", "sr")
SR_GROUP = 16  # elements per Philox call: four 32-bit rbits words of four elements each

PHILOX_M0, PHILOX_M1 = 0xD2511F53, 0xCD9E8D57
PHILOX_W0, PHILOX_W1 = 0x9E3779B9, 0xBB67AE85
PHILOX_ROUNDS = 10


def _philox_ptx() -> str:
    lines = [
        "{",
        ".reg .b32 c0, c1, c2, c3, k0, k1, h0, l0, h1, l1;",
        "mov.b32 c0, $4;",
        "mov.b32 c1, $5;",
        "mov.b32 c2, $6;",
        "mov.b32 c3, $7;",
        "mov.b32 k0, $8;",
        "mov.b32 k1, $9;",
    ]
    for r in range(PHILOX_ROUNDS):
        if r:
            lines += [f"add.u32 k0, k0, {PHILOX_W0};", f"add.u32 k1, k1, {PHILOX_W1};"]
        lines += [
            f"mul.hi.u32 h0, c0, {PHILOX_M0};",
            f"mul.lo.u32 l0, c0, {PHILOX_M0};",
            f"mul.hi.u32 h1, c2, {PHILOX_M1};",
            f"mul.lo.u32 l1, c2, {PHILOX_M1};",
            "xor.b32 c0, h1, c1;",
            "xor.b32 c0, c0, k0;",
            "mov.b32 c1, l1;",
            "xor.b32 c2, h0, c3;",
            "xor.b32 c2, c2, k1;",
            "mov.b32 c3, l0;",
        ]
    lines += ["mov.b32 $0, c0;", "mov.b32 $1, c1;", "mov.b32 $2, c2;", "mov.b32 $3, c3;", "}"]
    return "\n".join(lines)


_PHILOX_PTX = _philox_ptx()


@dsl_user_op
def philox4x32_10(c0, c1, c2, c3, k0, k1, *, loc=None, ip=None):
    """Philox4x32-10 of counter ``(c0, c1, c2, c3)`` under key ``(k0, k1)``: four ``Uint32`` words."""
    ty = T.i32()
    res = llvm.inline_asm(
        llvm.StructType.get_literal([ty, ty, ty, ty]),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (c0, c1, c2, c3, k0, k1)],
        _PHILOX_PTX,
        "=r,=r,=r,=r,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return [Uint32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4)]


def rbits_words(group, row, rng, first_word: int = 0, n_words: int = 4, word_base=None):
    """The rbits words of the 16-element group ``group`` (``column // 16``) of row ``row``. ``rng`` is the
    ``(seed_lo, seed_hi, offset_lo, offset_hi)`` tuple of ``Uint32`` loaded once per thread. Returns words
    ``first_word .. first_word + n_words - 1``, offset at run time by ``word_base`` (a thread that owns only part of a
    group: its first word index, a dynamic value) when given."""
    seed_lo, seed_hi, off_lo, off_hi = rng
    w = philox4x32_10(Uint32(group), Uint32(row), off_lo, off_hi, seed_lo, seed_hi)
    if word_base is None:
        return w[first_word : first_word + n_words]
    out = []
    for q in range(n_words):
        idx = word_base + q
        sel = w[3]
        for j in (2, 1, 0):
            sel = cutlass.select_(idx == j, w[j], sel)
        out.append(Uint32(sel))
    return out


@dsl_user_op
def cvt_rs_f32x8_to_e2m1x8(v0, v1, v2, v3, v4, v5, v6, v7, r0, r1, *, loc=None, ip=None) -> Uint32:
    """Two ``cvt.rs.satfinite.e2m1x4.f32``: elements 0..3 with rbits ``r0``, 4..7 with ``r1``; the packing of
    ``cvt_f32x8_to_e2m1x8`` (element ``2j`` in the low nibble of byte ``j``)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3, v4, v5, v6, v7)] + [Uint32(r).ir_value(loc=loc, ip=ip) for r in (r0, r1)],
            """
            {
                .reg .b16 lo, hi;
                cvt.rs.satfinite.e2m1x4.f32 lo, {$4, $3, $2, $1}, $9;
                cvt.rs.satfinite.e2m1x4.f32 hi, {$8, $7, $6, $5}, $10;
                mov.b32 $0, {lo, hi};
            }
            """,
            "=r,f,f,f,f,f,f,f,f,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def cvt_rs_f32x4_to_fp8x4(v0, v1, v2, v3, r, kind: cutlass.Constexpr[str], *, loc=None, ip=None) -> Uint32:
    """``cvt.rs.satfinite.{e4m3,e5m2}x4.f32``: element ``j`` in byte ``j``."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)] + [Uint32(r).ir_value(loc=loc, ip=ip)],
            f"cvt.rs.satfinite.{kind}x4.f32 $0, {{$4, $3, $2, $1}}, $5;",
            "=r,f,f,f,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


# ----------------------------------------------------------------------------- host side
def rng_state_tensor(rng, device):
    """The kernel's ``(seed_lo, seed_hi, offset_lo, offset_hi)`` int32 device tensor from ``rng``: a ``(seed, offset)``
    pair of Python ints, or an int64 device tensor ``[seed, offset]`` (read on the device at launch, so a CUDA graph
    replays with whatever the tensor holds then)."""
    import torch

    if isinstance(rng, torch.Tensor):
        if rng.dtype != torch.int64 or rng.numel() != 2:
            raise ValueError("an rng tensor is int64 [seed, offset]")
        return rng.to(device=device).reshape(2).contiguous().view(torch.int32)
    try:
        seed, offset = (int(v) for v in rng)
    except (TypeError, ValueError):
        raise ValueError("rng is a (seed, offset) pair of ints or an int64 tensor [seed, offset]") from None
    words = [(v >> s) & 0xFFFFFFFF for v in (seed, offset) for s in (0, 32)]
    out = torch.empty(4, dtype=torch.int32, device=device)
    for i, w in enumerate(words):  # device fills, not a host copy: capturable in a CUDA graph
        out[i].fill_(w - (1 << 32) if w >= (1 << 31) else w)
    return out


def philox4x32_10_ref(counter, key):
    """CPU reference of :func:`philox4x32_10` (numpy uint32 arrays broadcast elementwise)."""
    import numpy as np

    c = [np.asarray(v, dtype=np.uint64) & 0xFFFFFFFF for v in counter]
    k0, k1 = (np.asarray(v, dtype=np.uint64) & 0xFFFFFFFF for v in key)
    for r in range(PHILOX_ROUNDS):
        if r:
            k0, k1 = (k0 + PHILOX_W0) & 0xFFFFFFFF, (k1 + PHILOX_W1) & 0xFFFFFFFF
        p0, p1 = c[0] * PHILOX_M0, c[2] * PHILOX_M1
        h0, l0, h1, l1 = p0 >> 32, p0 & 0xFFFFFFFF, p1 >> 32, p1 & 0xFFFFFFFF
        c = [h1 ^ c[1] ^ k0, l1, h0 ^ c[3] ^ k1, l0]
    return [v.astype(np.uint32) for v in c]
