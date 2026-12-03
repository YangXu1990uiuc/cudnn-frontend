# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Fixed quadrant cooperation and its live-row safety bound."""

from dataclasses import dataclass, replace

from ..small_half_contract import in_domain

from .config import QUAD_ROWS

NAME = "sdpa_fwd_sm100_d64_quadrant"
TEMPLATE_NAME = "decode_d64_f16_quadrant"
KERNEL_FILE = "sm100/d64_f16_quadrant/kernel.py"
LEGACY_ROW = "sdpa_fwd_prefill_sm100"


@dataclass(frozen=True)
class Geometry:
    implementation: str = NAME
    template: str = TEMPLATE_NAME
    kernel_file: str = KERNEL_FILE
    lowering_row_name: str = LEGACY_ROW
    query_tile: int = 128
    cga: int = 1
    cluster_m: int = 1
    cta_group: int = 1
    decode_q_tile: int = 0
    d_flavor: int = 64

    def canonical_knobs(self, knobs):
        return replace(
            knobs,
            tile_m=self.query_tile,
            tile_n=128 if knobs.tile_n is None else knobs.tile_n,
            cga=self.cga,
            sched_policy=0 if knobs.sched_policy is None else knobs.sched_policy,
            pack_gqa=False if knobs.pack_gqa is None else knobs.pack_gqa,
            split_kv=1 if knobs.split_kv is None else knobs.split_kv,
        )

    def configure_params(self, params):
        return replace(
            params,
            d_flavor=self.d_flavor,
            cta_mma=1,
            decode_tile=self.d_flavor == 64,
            decode_quad=True,
            decode_q_tile=0,
            early_q=True,
            dual_kv_stream=False,
        )


def geometry(facts):
    """The geometry of an admitted graph: D64 through the D64 envelope, exact D128 otherwise."""
    return Geometry(d_flavor=64 if max(facts.d_qk, facts.d_v) <= 64 else 128)


# The SM counts of the parts the D128 form is placed on by default (B200, B300). Grace-Blackwell boards (152 SMs) keep the single-Q tile
# until the form is timed there; an explicit engine pin still admits it.
D128_DEFAULT_SM_COUNTS = frozenset({148})


def d128_default_part(sm_count):
    """Whether default selection may place the D128 form on a part with ``sm_count`` SMs."""
    return sm_count in D128_DEFAULT_SM_COUNTS


def live_rows_fit(s_q, pack_g):
    """The live-row bound: a packed group dividing one lane quadrant, and at most that many rows."""
    return QUAD_ROWS % pack_g == 0 and 0 < s_q * pack_g <= QUAD_ROWS


def mismatch(facts, knobs):
    if not in_domain(facts) or not (max(facts.d_qk, facts.d_v) <= 64 or (facts.d_qk, facts.d_v) == (128, 128)):
        return "quadrant half implementation requires the D64 envelope or exact D128 on SM100/SM103"
    if not facts.uniform_dtype:
        return "quadrant cooperation requires uniform half Q/K/V"
    if facts.thd or facts.has_bias or facts.has_kv_mask:
        return "quadrant cooperation does not support THD, bias or KV-mask operands"
    if facts.h_q <= 0 or facts.h_kv <= 0 or facts.h_q % facts.h_kv:
        return "quadrant cooperation requires an integral positive head ratio"
    pack_g = facts.h_q // facts.h_kv if knobs is not None and knobs.pack_gqa else 1
    if not live_rows_fit(facts.s_q, pack_g):
        return "quadrant cooperation requires a packed group dividing 32 and at most 32 live Q rows"
    if knobs is not None and (knobs.cga not in (None, 1) or knobs.tile_m not in (None, 128) or knobs.tile_n not in (None, 128)):
        return "quadrant cooperation requires a 128x128 physical tile and one CTA"
    return None
