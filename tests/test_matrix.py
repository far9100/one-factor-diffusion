# cell id 文法與 §6 矩陣的測試。
"""cell id 是整個專案的主鍵，所以它必須可無歧義反解，且矩陣內不得碰撞。

碰撞的後果不是報錯而是靜默：在「永不覆寫」的規則下，第二個映到同一個 id 的設定
會被當成已完成而跳過，然後在表格裡繼承第一個設定的數字。
"""

from __future__ import annotations

import pytest

from genlab.config import default_profile
from genlab.matrix import (
    MODELS,
    TRAIN_SEEDS,
    Cell,
    axis_of,
    build_matrix,
    format_w,
    make_cell_id,
    parse_cell_id,
)


def test_matrix_has_108_cells() -> None:
    assert len(build_matrix()) == 108


def test_matrix_ids_are_unique() -> None:
    cells = build_matrix()
    ids = [c.cell_id for c in cells]
    assert len(set(ids)) == len(ids)


def test_every_id_round_trips() -> None:
    for cell in build_matrix():
        back = parse_cell_id(cell.cell_id)
        assert back == cell


def test_family_counts_match_section_6() -> None:
    cells = build_matrix()
    counts: dict[tuple[str, str], int] = {}
    for c in cells:
        counts[(c.model, c.sampler)] = counts.get((c.model, c.sampler), 0) + 1
    # 基準 18、軸向 A 18 + 9、軸向 B 18 + 9、軸向 C 18、軸向 D 18
    assert counts[("ddpm_unet_pixel", "ancestral")] == 18
    assert counts[("ddpm_unet_pixel", "ddim")] == 27
    assert counts[("fm_unet_pixel", "euler")] == 27
    assert counts[("ddpm_unet_latent", "ancestral")] == 18
    assert counts[("ddpm_dit_pixel", "ancestral")] == 18


def test_all_models_and_seeds_appear() -> None:
    cells = build_matrix()
    assert {c.model for c in cells} == set(MODELS)
    assert {c.train_seed for c in cells} == set(TRAIN_SEEDS)


def test_axis_assignment() -> None:
    assert axis_of("ddpm_unet_pixel", "ancestral") == "baseline"
    assert axis_of("ddpm_unet_pixel", "ddim") == "A"
    assert axis_of("fm_unet_pixel", "euler") == "B"
    assert axis_of("ddpm_unet_latent", "ancestral") == "C"
    assert axis_of("ddpm_dit_pixel", "ancestral") == "D"
    with pytest.raises(ValueError):
        axis_of("ddpm_dit_pixel", "ddim")  # 不在矩陣裡的組合


def test_cell_id_shape() -> None:
    assert make_cell_id("ddpm_unet_pixel", "ancestral", 1000, 2.0, 0) == "ddpm_unet_pixel-ancestral1000-w2.0-s0"
    assert make_cell_id("fm_unet_pixel", "euler", 50, 1.0, 2) == "fm_unet_pixel-euler50-w1.0-s2"


def test_format_w_rejects_lossy_weights() -> None:
    # 2.25 會被格式化成 "2.2"，於是與 w = 2.2 的格位碰撞並被靜默跳過。
    assert format_w(2.0) == "2.0"
    assert format_w(1.5) == "1.5"
    with pytest.raises(ValueError):
        format_w(2.25)


def test_parse_rejects_malformed_ids() -> None:
    for bad in [
        "ddpm_unet_pixel-ancestral-w2.0-s0",   # 缺步數
        "unknown_model-ddim50-w2.0-s0",        # 模型不在清單內
        "ddpm_unet_pixel-sde50-w2.0-s0",       # 取樣器不在清單內
        "ddpm_unet_pixel-ddim50-w2.0",         # 缺訓練種子
    ]:
        with pytest.raises(ValueError):
            parse_cell_id(bad)


def test_nfe_accounts_for_guidance() -> None:
    # w = 1 是純條件生成，那一次雙倍前向可以省掉（§4.2）。
    assert Cell("ddpm_unet_pixel", "ddim", 50, 1.0, 0).nfe == 50
    assert Cell("ddpm_unet_pixel", "ddim", 50, 2.0, 0).nfe == 100
    assert Cell("ddpm_unet_pixel", "ancestral", 1000, 2.0, 0).nfe == 2000


def test_w_main_cells_exist_for_every_axis() -> None:
    cfg = default_profile().evaluation
    main_cells = [c for c in build_matrix() if c.w == cfg.w_main]
    axes = {c.axis for c in main_cells}
    assert axes == {"baseline", "A", "B", "C", "D"}
