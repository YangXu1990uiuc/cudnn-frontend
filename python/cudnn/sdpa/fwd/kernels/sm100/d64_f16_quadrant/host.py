# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Fixed quadrant entry sharing the graph lowering framework."""

from .contract import geometry


def lower(spec, facts, knobs, *, lower_impl, knob_type):
    selected = geometry(facts)
    return lower_impl(spec, facts, selected.canonical_knobs(knobs or knob_type()), selected_kernel=selected)
