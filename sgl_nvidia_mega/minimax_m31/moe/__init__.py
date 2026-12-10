# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The FFN sublayer of a covered step the stock executor runs: SGLang's own
``MiniMaxM3MLP`` (the leading dense layers) or ``MiniMaxM3MoE`` (the others, its
finalize deferred into the next boundary)."""

from __future__ import annotations

from typing import Any

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/models/minimax_m3.py": ("mlp", "forward(forward_batch)"),
}


def step(layer, x, st) -> Any:
    """``layer``'s FFN output from its normed input ``x``: an unreduced partial, or the
    MoE's deferred-finalize handoff (``MiniMaxM3DecoderLayer.forward``'s
    ``self.mlp(hidden_states, forward_batch=forward_batch)``)."""
    return layer.mlp(x, forward_batch=st.fb)
