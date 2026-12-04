# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SM100 D512 backward rows (role-split, 2x2) decline every THD graph.

A (sequence, kv-head) dK/dV block can come back NaN when a sequence's last row fully underflows and its length is off the
64-row tile; the per-sequence lengths are device data, so plan time cannot tell. The graph is declined at support and the
backend serves it.
"""

import pytest
import torch

import cudnn
from frost_test_utils import requires_dsl, requires_pre_rubin_blackwell
import test_sdpa_bwd_thd_sm100 as base

pytestmark = [pytest.mark.L0, pytest.mark.d512_thd_guard, requires_pre_rubin_blackwell, requires_dsl]


@pytest.mark.parametrize("engine", ["sdpa_bwd_sm100_d512_role_split", "sdpa_bwd_sm100_d512_2x2"])
def test_d512_bwd_declines_thd(engine):
    case = base._thd_case((90, 40, 33), (90, 40, 33), 4, 512, torch.bfloat16, hkv=2)
    g, _, _ = base._build_thd_bwd_graph(case, hkv=2, stats_layout="token_major")
    g.validate()
    g.build_operation_graph()
    try:
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    except cudnn.cudnnGraphNotSupportedError:
        return
    names = [g.get_plan_name_at_index(i) for i in range(g.get_execution_plan_count())]
    assert not any(engine in name for name in names), f"{engine} must decline THD; offered {names}"
