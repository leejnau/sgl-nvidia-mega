# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Build-time agreement over the TP group: a refusal on every rank when the ranks
differ (``agree_tp``: SGLang's ``megakernel_agree``)."""

from __future__ import annotations

from typing import Any

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/kernel_plugins/nvidia/binding.py": (
        "megakernel_agree",
        "megakernel_agree(what)",
    ),
}


def agree_tp(value: Any, *, what: str) -> None:
    """Raise on every rank unless every TP rank holds ``value`` (a collective)."""
    from sglang.srt.kernel_plugins.nvidia.binding import megakernel_agree

    megakernel_agree(value, what=what)
