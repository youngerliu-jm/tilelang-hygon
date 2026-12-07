# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""CPU contract tests for INT8 WASP HyTiS tail planner and schedule selector."""

import pytest

from perf.convolution.conv_int8 import (
    _map_tile_id_py,
    _plan_int8_hytis_tail,
    _select_adaptive_tile_layout,
)
from perf.convolution.conv_int8_api import auto_select_int8_schedule


def test_plan_int8_hytis_tail_two_level():
    # Case 1/2/3/4 on 96 CU: 392 tiles = 4 waves of 96 + 8 tail tiles -> 64x 64x128 L2 tiles (factor=8).
    plan = _plan_int8_hytis_tail(392, 96, 256, 256, True, 2)
    assert plan is not None
    assert plan["n1_waves"] == 4
    assert plan["n1_tiles"] == 384
    assert plan["rem_tiles"] == 8
    assert plan["l2_block_m"] == 64
    assert plan["l2_half_m"] == 32
    assert plan["l2_block_n"] == 128
    assert plan["factor"] == 8
    assert plan["n2_tiles"] == 64
    assert plan["lo_only"] is False

    # Fallback to 128x128 (factor=4) when 64x128 exceeds 1 wave (e.g. rem=16 -> 16*8=128>96, 16*4=64<=96)
    # or when allow_m64=False (use_dsl_matrix_store).
    plan_fb = _plan_int8_hytis_tail(96 + 16, 96, 256, 256, True, 2)
    assert plan_fb is not None and plan_fb["l2_block_m"] == 128 and plan_fb["factor"] == 4
    plan_dsl = _plan_int8_hytis_tail(392, 96, 256, 256, True, 2, allow_m64=False)
    assert plan_dsl is not None and plan_dsl["l2_block_m"] == 128 and plan_dsl["factor"] == 4


def test_plan_int8_hytis_tail_lo_only():
    # Tiny batch: 8 tiles on 96 CU -> LO-only 64x 64x128 tiles.
    plan = _plan_int8_hytis_tail(8, 96, 256, 256, True, 4)
    assert plan is not None
    assert plan["lo_only"] is True
    assert plan["n1_waves"] == 0
    assert plan["l2_block_m"] == 64
    assert plan["n2_tiles"] == 64


def test_plan_int8_hytis_tail_inactive():
    # Exact multiple of CUs -> no tail.
    assert _plan_int8_hytis_tail(384, 96, 256, 256, True, 2) is None
    # Disabled.
    assert _plan_int8_hytis_tail(392, 96, 256, 256, False, 2) is None
    # Tail too large to fit in 1 wave at factor=4 (25 * 4 = 100 > 96).
    assert _plan_int8_hytis_tail(96 + 25, 96, 256, 256, True, 2) is None
    # Already 128x128 -> no finer hardware-aligned Level 2.
    assert _plan_int8_hytis_tail(10, 8, 128, 128, True, 2) is None


def test_adaptive_tile_layout_bijection():
    m_tiles, n_tiles = 12, 16
    kind, gs = _select_adaptive_tile_layout(m_tiles, n_tiles, 48, 256, 256, m_tiles * n_tiles)
    seen = {_map_tile_id_py(tid, m_tiles, n_tiles, kind, gs) for tid in range(m_tiles * n_tiles)}
    assert len(seen) == m_tiles * n_tiles


def test_auto_select_int8_schedule():
    # Large batch Case 2 (1x1, 50176 pixels, IC=2048, OC=512, 96 CU)
    cfg_c2 = auto_select_int8_schedule(1024 * 7 * 7, 2048, 512, 96)
    assert cfg_c2["block_M"] == 256 and cfg_c2["block_N"] == 256
    assert cfg_c2["block_K"] == 128 and cfg_c2["num_stages"] == 2
    assert cfg_c2["use_hytis"] is True
    assert cfg_c2["group_oc_tiles_on_die"] is True

    # Large batch Case 4 (3x3, 100352 pixels, IC=256, OC=256, 96 CU)
    cfg_c4 = auto_select_int8_schedule(512 * 14 * 14, 256, 256, 96)
    assert cfg_c4["block_M"] == 256 and cfg_c4["block_N"] == 256
    assert cfg_c4["block_K"] == 128 and cfg_c4["num_stages"] == 2
    assert cfg_c4["use_hytis"] is True
    assert cfg_c4["group_oc_tiles_on_die"] is False

    # Small-medium batch (N=128 on Case 2 -> 50 tiles on 96 CU -> Route A 128x128 BK=256 2s)
    cfg_med = auto_select_int8_schedule(128 * 7 * 7, 2048, 512, 96)
    assert cfg_med["block_M"] == 128 and cfg_med["block_N"] == 128
    assert cfg_med["block_K"] == 256 and cfg_med["num_stages"] == 2
    assert cfg_med["use_hytis"] is True

    # Tiny batch (N=16 on Case 2 -> 8 tiles <= 24 -> 256x256 BK=64 4s LO-only)
    cfg_tiny = auto_select_int8_schedule(16 * 7 * 7, 2048, 512, 96)
    assert cfg_tiny["block_M"] == 256 and cfg_tiny["block_N"] == 256
    assert cfg_tiny["block_K"] == 64 and cfg_tiny["num_stages"] == 4
    assert cfg_tiny["use_hytis"] is True
    assert cfg_tiny["group_oc_tiles_on_die"] is False
