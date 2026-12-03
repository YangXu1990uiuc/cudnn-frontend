# SM100/SM103 half quadrant cooperation

`sdpa_fwd_sm100_d64_quadrant` fixes the quadrant-cooperative main implementation in two geometries: the D64 physical envelope for exact D32/D64, and exact D128. Each quadrant owns a key partition and combines partial output/Stats. The live query extent, after optional GQA packing, must be at most 32 rows; the packed group must divide 32. The scheme and its D64 form come from PR #1627 (yanzhuo607).

`contract.py` owns admission and fixed geometry, `config.py` owns the configuration factory, and `host.py` calls the common lowering service with this fixed `kernel.py`. The public physical tile is 128x128 with one CTA. THD, bias, KV-mask and mixed FP8 KV forms are outside this owner's contract.

The merge stages each quadrant's partial O in SMEM. D64 uses two dedicated parity buffers. At D128 those buffers would not fit beside the three KV stages, so the merge runs two 64-column passes through the 32 KiB Q slab, and the next unit's Q load waits for the merge (`mb_q_o_alias`, arrived by the correction lanes).

Candidate selection stays centralized. The general single-Q implementation has a separate owner and directory; no shape-dependent switch to that body occurs while replaying this owner's engine/knob record.
