# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Independent configuration for the quadrant-cooperative main implementation (D64 and D128 geometries)."""

from dataclasses import dataclass
from typing import Tuple
from cudnn.frost.tile_dsl.constants import DTYPE_FP16, DTYPE_BF16, DTYPE_E4M3, DTYPE_E5M2, MASK_NONE, SCHED_NATURAL
from cudnn.sdpa.fwd.config_common import (
    TemplateParams,
    TmaIters,
    _validate_params,
    _mask_flags_from,
    _pack_g,
    _tma_iters,
    bpe,
    q_swz_bytes,
    v_swz_bytes,
    o_swz_bytes,
    rescale_threshold,
    tile_k_hw,
)

_SM100_MAX_DYN_SMEM = 227 * 1024

QUAD_ROWS = 32  # live Q rows of one TMEM lane quadrant: the rows replicated into all four
QUAD_O_COLS = 64  # fp32 O columns staged per merge pass
QUAD_STRIDE = 68  # fp32 words per row of the dedicated staging buffers: the O columns, (max, sum), two pad words (16 B aligned)
QUAD_GEOMETRIES = (64, 128)  # TILE_K == TILE_O


def quad_slab_staging(cfg) -> bool:
    """Whether the merge stages O in the Q slab, one 64-column pass at a time.

    Two dedicated parity buffers (``2 x 4 x QUAD_ROWS x QUAD_STRIDE`` fp32) fit beside the D64 pipeline. At D128 they would
    need 132 KiB next to 224 KiB of Q/K/V, so each pass reuses the 32 KiB Q slab, which is exactly one pass of four quadrants.
    """
    return cfg.TILE_O > QUAD_O_COLS


def quad_merge_smem_bytes(cfg) -> int:
    """SMEM the merge adds beside the pipeline buffers."""
    if quad_slab_staging(cfg):
        return 4 * QUAD_ROWS * 2 * 4  # (max, sum) per quadrant row; O goes through the Q slab
    return 2 * 4 * QUAD_ROWS * QUAD_STRIDE * 4


@dataclass(frozen=True)
class CfgQuadrant:
    PADDED_TAIL_FORM: int = 0
    DEAD_SUBTILE_QUIET: int = 0
    BIAS_MODE: int = 0
    BIAS_RESIDENT_TILES: int = 0
    BIAS_BLOCK_ROWS: int = 0
    BIAS_SWZ_BYTES: int = 128
    BIAS_BOXES_PER_TILE: int = 0
    BIAS_EMPTY_ARRIVERS: int = 0
    KV_MASK_FORM: int = 0
    N_CHUNK: int = 0
    STAGES_BIAS: int = 0
    BIAS_MAX_FORM: int = 0
    S_SLOTS: int = 1
    BIAS_MCAST_CTAS: int = 1
    Q_IN_TMEM: int = 0
    TILE_M: int = 128
    TILE_N: int = 128
    TILE_K: int = 64
    TILE_O: int = 64
    DTYPE_QKV: int = DTYPE_FP16
    DTYPE_O: int = DTYPE_FP16
    BPE: int = 2
    BPE_V: int = 2
    PV_BF16: int = 0
    EMIT_AMAX_O: int = 1
    BPE_O: int = 2
    O_BLOCK_SCALE: int = 0
    O_PACK_DIV: int = 1
    CGA_M: int = 1
    CGA_N: int = 1
    CTA_MMA: int = 1
    QO_ALIAS: int = 1
    SPLIT_PIPELINE: int = 0
    Q_SWZ_BYTES: int = 128
    K_SWZ_BYTES: int = 128
    V_SWZ_BYTES: int = 128
    O_SWZ_BYTES: int = 128
    TILE_K_HW_BMM1: int = 16
    TILE_K_HW_BMM2: int = 16
    TILES_Q: int = 1
    Q_TILES_LIVE: int = 1
    DUAL_KV_STREAM: int = 0
    SCHEDULER_STAGES: int = 2
    STAGES_KV: int = 3
    SOFTMAX_WARPGROUPS: int = 1
    CORRECTION_WARPS: int = 4
    SOFTMAX_REGS: int = 240
    CORRECTION_REGS: int = 96
    MMA_REGS: int = 40
    TMALDG_REGS: int = 40
    TMASTG_REGS: int = 40
    SCHEDULER_REGS: int = 40
    OTHER_REGS: int = 40
    RESCALE_THRESHOLD: float = 8.0
    MASK_FLAGS: int = MASK_NONE
    WINDOW_LEFT: int = 0
    WINDOW_RIGHT: int = 0
    HAS_SINK: int = 0
    STATS_LOG2: int = 0
    BOTTOM_RIGHT: int = 0
    L2_SIZE_MIB: int = 60
    SCHEDULER_POLICY: int = SCHED_NATURAL
    N_BMM2_CHUNKS: int = 128 // 64
    BMM2_CHUNK_SIZE: int = 64
    TOTAL_WARPS: int = 12
    THREADS_PER_CTA: int = 12 * 32
    SOFTMAX_WG_WARPS: int = 4
    OTHER_WARPS: int = 4
    SOFTMAX_WG0_BASE: int = 0
    SOFTMAX_WG1_BASE: int = 4
    CORR_WARP_BASE: int = 4
    MMA_WARP_ID: int = 8
    TMALDG_WARP_ID: int = 9
    TMASTG_WARP_ID: int = 10
    SCHED_WARP_ID: int = 11
    ONE_LANE: int = 1
    ONE_WARP: int = 32
    SOFTMAX_LANES: int = 128
    CORR_LANES: int = 128
    SOFTMAX_PLUS_CORR: int = 256
    READ_TILE_ARRIVERS: int = 11
    SEQ_KV_LENS_PRESENT: int = 0
    SEQ_Q_LENS_PRESENT: int = 0
    THD_VARLEN: int = 0
    SPLIT_KV: int = 1
    PACK_GQA: int = 0
    QH_PER_KH: int = 1
    PACK_G: int = 1
    PAGED_KV: int = 0
    PAGE_SIZE: int = 0
    DTYPE_KV: int = -1


def _d128_smem_bytes(cfg) -> int:
    """Data-buffer SMEM for the d128 pipeline (barriers/TMEM ptr are noise).

    Q and O are TILES_Q slabs each; under QO_ALIAS they share one slab sized to
    the larger.  K/V are STAGES_KV buffers each, and their PER-CTA size is
    divided by CTA_MMA because the cga2 collective MMA lets a CTA pair hold half
    of every tile.  That divisor is exactly what cga1 gives up, which is why
    cga1 needs the Q/O alias to break even:

        cga2, no alias : 64(Q) + 64(O) + 32(K) + 32(V) = 192 KiB
        cga1, no alias : 64(Q) + 64(O) + 64(K) + 64(V) = 256 KiB  (over cap)
        cga1, alias    : 64(Q u O)     + 64(K) + 64(V) = 192 KiB
    """
    q_slab = cfg.TILE_M * cfg.TILE_K * cfg.BPE
    o_slab = cfg.TILE_M * cfg.TILE_O * cfg.BPE_O // cfg.O_PACK_DIV
    # Two KV streams over one Q tile: one Q slab and one O slab (the fp8 kernel
    # never aliases them), while P stays one tile per stream.
    q_tiles = getattr(cfg, "Q_TILES_LIVE", cfg.TILES_Q) if getattr(cfg, "DUAL_KV_STREAM", 0) else cfg.TILES_Q
    qo = q_tiles * (max(q_slab, o_slab) if cfg.QO_ALIAS else q_slab + o_slab)
    k = cfg.STAGES_KV * (cfg.TILE_N * cfg.TILE_K * cfg.BPE // cfg.CTA_MMA)
    v = cfg.STAGES_KV * (cfg.TILE_O * cfg.TILE_N * cfg.BPE_V // cfg.CTA_MMA)
    # The per-tensor FP8 kernel stages P (TILE_M x TILE_N fp8 per Q sub-tile) in SMEM so the next
    # step's QK^T can overlap the softmax; counted for every quantized row (pessimistic for MXFP8).
    p = cfg.TILES_Q * cfg.TILE_M * cfg.TILE_N * cfg.BPE if cfg.DTYPE_QKV <= 1 else 0
    raw_kv = max(cfg.TILE_N * cfg.TILE_K, cfg.TILE_O * cfg.TILE_N) // cfg.CTA_MMA if cfg.DTYPE_KV in (DTYPE_E4M3, DTYPE_E5M2) and cfg.DTYPE_QKV > 1 else 0
    return qo + k + v + p + raw_kv


def _validate_cfg_quadrant(cfg: CfgQuadrant) -> None:
    """Consistency checks on the quadrant decode-tile geometry: the single-Q role layout at D64 or D128 plus the merge staging."""
    smem = _d128_smem_bytes(cfg) + quad_merge_smem_bytes(cfg)
    checks = (
        (
            cfg.Q_TILES_LIVE == cfg.TILES_Q == 1 and cfg.DUAL_KV_STREAM == 0,
            "quadrant: one live Q tile, no second KV stream (Q_TILES_LIVE / DUAL_KV_STREAM must not inherit CfgD128's defaults)",
        ),
        (cfg.DTYPE_QKV in (DTYPE_BF16, DTYPE_FP16), "quadrant: f16/bf16 only"),
        (cfg.DTYPE_O == cfg.DTYPE_QKV, "quadrant: DTYPE_O must equal DTYPE_QKV"),
        (cfg.MMA_REGS == cfg.TMALDG_REGS == cfg.TMASTG_REGS == cfg.SCHEDULER_REGS, "quadrant: MMA/TMALDG/TMASTG/SCHEDULER regs must match"),
        (cfg.MMA_REGS + cfg.CORRECTION_REGS + cfg.SOFTMAX_WARPGROUPS * cfg.SOFTMAX_REGS <= 512, "quadrant: register budget over 512"),
        (cfg.MMA_REGS % 8 == 0 and cfg.CORRECTION_REGS % 8 == 0 and cfg.SOFTMAX_REGS % 8 == 0, "quadrant: per-role regs must be multiples of 8"),
        (cfg.CGA_M == 1 and cfg.CTA_MMA == 1, "quadrant: one independent CTA per tile (cga1)"),
        (cfg.QO_ALIAS == 1, "quadrant: Q and O share one SMEM slab"),
        (cfg.TILES_Q == 1, "quadrant: TILES_Q must be 1 (one 128-row Q tile per CTA)"),
        (
            cfg.TILE_M == 128 and cfg.TILE_N == 128 and cfg.TILE_K == cfg.TILE_O and cfg.TILE_O in QUAD_GEOMETRIES,
            "quadrant: 128x128 tiles, d_qk = d_v = 64 or 128",
        ),
        (cfg.STAGES_KV == 3, "quadrant: STAGES_KV must be 3"),
        (smem <= _SM100_MAX_DYN_SMEM, f"quadrant: SMEM {smem / 1024:.1f} KiB over the SM100 {_SM100_MAX_DYN_SMEM // 1024} KiB per-CTA cap"),
        (
            not quad_slab_staging(cfg) or cfg.TILE_M * cfg.TILE_K * cfg.BPE >= 4 * QUAD_ROWS * QUAD_O_COLS * 4,
            "quadrant: one merge pass must fit the Q slab",
        ),
        (cfg.DTYPE_KV == -1, "quadrant: uniform half Q/K/V only"),
        (cfg.SOFTMAX_WARPGROUPS == 1 and cfg.CORRECTION_WARPS == 4, "quadrant: one softmax warpgroup, four correction warps"),
        (cfg.TOTAL_WARPS == 12 and cfg.THREADS_PER_CTA == 384, "quadrant: 12 warps / 384 threads"),
        (
            cfg.SOFTMAX_WG0_BASE == 0
            and cfg.CORR_WARP_BASE == 4
            and cfg.MMA_WARP_ID == 8
            and cfg.TMALDG_WARP_ID == 9
            and cfg.TMASTG_WARP_ID == 10
            and cfg.SCHED_WARP_ID == 11,
            "quadrant: role layout and warp count disagree",
        ),
        (cfg.READ_TILE_ARRIVERS == 11, f"quadrant: expected READ_TILE_ARRIVERS=11, got {cfg.READ_TILE_ARRIVERS}"),
        (cfg.TILE_K_HW_BMM1 == 16 and cfg.TILE_K_HW_BMM2 == 16, "quadrant: f16 K=16 MMA phases"),
        (not cfg.THD_VARLEN or cfg.PAGED_KV or cfg.SPLIT_KV > 1, "quadrant: unsplit THD requires paged KV"),
        (cfg.N_BMM2_CHUNKS * cfg.BMM2_CHUNK_SIZE == cfg.TILE_N, "quadrant: BMM2 chunking is TILE_N-derived"),
        (
            cfg.Q_SWZ_BYTES == 128 and cfg.K_SWZ_BYTES == 128 and cfg.V_SWZ_BYTES == 128 and cfg.O_SWZ_BYTES == 128,
            "quadrant: 128 B swizzle on every operand",
        ),
    )
    for ok, msg in checks:
        if not ok:
            raise ValueError(msg)


def make_cfg_quadrant(params: TemplateParams) -> Tuple[CfgQuadrant, TmaIters]:
    """Config for ``sm100/d64_f16_quadrant/kernel.py`` at ``d_flavor`` 64 or 128 and ``cta_mma=1``.  Backstop, like every ``make_cfg_*``.

    D64 is the d64 decode tile (``decode_tile``); D128 is the d128 cga1 tile, which needs no such flag.
    """
    if not params.decode_quad or params.d_flavor not in QUAD_GEOMETRIES:
        raise ValueError("quadrant configuration requires the D64 or D128 quadrant implementation")
    d = params.d_flavor
    _validate_params(f"d{d}", params)
    if d == 64 and not params.decode_tile:
        raise ValueError("d64 decode: this tile is selected by decode_tile=True (the d64 prefill leg also runs cga1)")
    if params.cta_mma != 1:
        raise ValueError(f"quadrant: the decode tile is cga1 only (cta_mma=1); got cta_mma={params.cta_mma}")
    if params.dtype_qkv not in (DTYPE_BF16, DTYPE_FP16):
        raise ValueError(f"quadrant: f16/bf16 inputs only (DTYPE_QKV 2/3); got {params.dtype_qkv}")
    if params.dtype_kv != -1:
        raise ValueError("quadrant: independent FP8 KV storage is not served")
    if params.thd_varlen and not params.paged_kv and params.split_kv == 1:
        # Nonpaged split loads use compact or per-sequence input descriptors;
        # the shared combine owns final O/Stats origins. Unsplit stays on prefill.
        raise ValueError("quadrant: unsplit THD requires paged KV")
    if params.pv_bf16 or not params.emit_amax_o:
        raise ValueError("quadrant: pv_bf16 / emit_amax_o are MXFP8-only experiment axes")
    b = bpe(params.dtype_qkv)
    dtype_o = params.dtype_qkv if params.dtype_o < 0 else params.dtype_o
    cfg = CfgQuadrant(
        TILE_K=d,
        TILE_O=d,
        THD_VARLEN=int(params.thd_varlen),
        DTYPE_QKV=params.dtype_qkv,
        DTYPE_O=dtype_o,
        BPE=b,
        BPE_V=b,
        BPE_O=bpe(dtype_o),
        Q_SWZ_BYTES=q_swz_bytes(d, b),
        K_SWZ_BYTES=q_swz_bytes(d, b),
        V_SWZ_BYTES=v_swz_bytes(d, 1, b),
        O_SWZ_BYTES=o_swz_bytes(d, bpe(dtype_o)),
        RESCALE_THRESHOLD=rescale_threshold(params.dtype_qkv),
        TILE_K_HW_BMM1=tile_k_hw(params.dtype_qkv),
        TILE_K_HW_BMM2=tile_k_hw(params.dtype_qkv),
        MASK_FLAGS=_mask_flags_from(params),
        WINDOW_LEFT=params.window_left or 0,
        WINDOW_RIGHT=params.window_right or 0,
        HAS_SINK=int(params.has_sink),
        STATS_LOG2=int(params.stats_log2),
        BOTTOM_RIGHT=int(params.bottom_right),
        SCHEDULER_POLICY=params.sched_policy,
        SEQ_KV_LENS_PRESENT=int(params.seq_kv_lens_present),
        SEQ_Q_LENS_PRESENT=int(params.seq_q_lens_present),
        SPLIT_KV=int(params.split_kv),
        PACK_GQA=int(params.pack_gqa),
        QH_PER_KH=int(params.qh_per_kh),
        # The shared single-Q body addresses packed rows through PACK_G,
        # including a proper divisor of G on the native-width SM107 split leg.
        # SM100 graph admission retains its existing whole-group domain.
        PACK_G=_pack_g(params, CfgQuadrant.TILE_M, partial=True),
        PAGED_KV=int(params.paged_kv),
        PAGE_SIZE=int(params.page_size),
    )
    _validate_cfg_quadrant(cfg)
    return cfg, _tma_iters(cfg)
