# Phase 8 消融矩陣與變體表的測試（plan.md §6）。
"""消融格位寫到 `results/phase8/ablation/`，與主矩陣完全分開。

這裡守三件事：格數 72（§6 的表逐列加總）、與主矩陣沒有任何 id 重疊（否則同一格會
在兩個目錄各有一份 JSON）、每個變體都能解析回一個基底模型且只改它說要改的欄位。
"""

from __future__ import annotations

from dataclasses import replace

from genlab.config import default_profile
from genlab.matrix import (
    E_LIK_VARIANTS,
    MODELS,
    PILOT_VARIANTS,
    VARIANTS,
    base_model,
    build_ablation_matrix,
    build_matrix,
    known_models,
    parse_cell_id,
)


def test_ablation_matrix_has_72_cells() -> None:
    cells = build_ablation_matrix()
    assert len(cells) == 72
    ids = [c.cell_id for c in cells]
    assert len(set(ids)) == 72


def test_ablation_groups_add_up_as_in_section_6() -> None:
    cells = build_ablation_matrix()
    by_model: dict[str, int] = {}
    for c in cells:
        by_model[c.model] = by_model.get(c.model, 0) + 1
    # E-dz 4 × 2、E-beta 4 × 2、E-lik 5 × 2 × 3 種子、E-gate 2、C-cov 3 種子、F-ema 3 種子 × 2、其餘 F 6 × 2、F0 3
    assert sum(by_model[f"cvae_bern_pixel_dz{d}"] for d in (2, 10, 50, 200)) == 8
    assert sum(by_model[f"cvae_bern_pixel_beta{b}"] for b in ("025", "05", "2", "4")) == 8
    assert len(E_LIK_VARIANTS) == 5 and all(by_model[name] == 6 for name in E_LIK_VARIANTS)
    assert by_model["ae_prior_latent_k1"] == 3
    assert by_model["cvae_bern_pixel"] == 1 and by_model["cvae_bern_pixel_gmm30"] == 1
    assert by_model["cgan_sn_pixel_noema"] == 6
    assert sum(by_model[f"cgan_sn_pixel_{v}"] for v in ("nosn", "nosnns", "ndis1", "ndis5", "concat", "orth")) == 12
    assert sum(by_model[f"cgan_mlp2014_pixel_{v}"] for v in ("r1", "adam", "minimax")) == 3


def test_e_lik_rows_report_prior_and_gmm_at_the_main_temperature() -> None:
    """E-lik 的五列（含降為消融的舊主設定 `cvae_cb_pixel`）：同一個解碼器換先驗，τ = 1 的 prior 與 gmm，三個種子各一格。"""
    cfg = default_profile().evaluation
    cells = build_ablation_matrix()
    for name in E_LIK_VARIANTS:
        mine = {(c.sampler, c.value, c.train_seed) for c in cells if c.model == name}
        assert mine == {(sampler, cfg.tau_main, seed) for sampler in ("prior", "gmm") for seed in (0, 1, 2)}, name
    # 舊主設定的兩個格位 id 一字不變，搬到消融目錄的 JSON 才對得上
    ids = {c.cell_id for c in cells}
    assert {"cvae_cb_pixel-prior1-tau1.0-s0", "cvae_cb_pixel-gmm1-tau1.0-s0"} <= ids
    assert VARIANTS["cvae_cb_pixel"].base == "cvae_bern_pixel"
    assert dict(VARIANTS["cvae_cb_pixel"].overrides) == {"likelihood": "cb", "data": "grey"}
    # Phase 9：γ = 0.01 的扭曲變體與 γ = 0.1 的只差 warp_gamma 一個設定
    warp = dict(VARIANTS["cvae_bern_pixel_cbwarp"].overrides)
    warp001 = dict(VARIANTS["cvae_bern_pixel_cbwarp001"].overrides)
    assert {key: value for key, value in warp001.items() if warp.get(key) != value} == {"warp_gamma": 0.01}
    assert set(warp001) - set(warp) == {"warp_gamma"} and default_profile().vae.warp_gamma == 0.1


def test_ablation_cells_do_not_overlap_the_main_matrix() -> None:
    main_ids = {c.cell_id for c in build_matrix()}
    assert not main_ids & {c.cell_id for c in build_ablation_matrix()}


def test_ablation_cells_use_the_main_value_and_one_sharpened_value() -> None:
    cfg = default_profile().evaluation
    for c in build_ablation_matrix():
        if c.knob == "tau":
            assert c.value in (cfg.tau_main, cfg.ablation_tau)
        else:
            assert c.value in (cfg.psi_main, cfg.ablation_psi)
        assert c.steps == 1 and c.nfe == 1
        # 消融的 id 也要能反解回同一格
        assert parse_cell_id(c.cell_id) == c


def test_variants_resolve_to_a_base_model_and_change_one_block() -> None:
    profile = default_profile()
    for name, variant in VARIANTS.items():
        assert variant.base in MODELS
        assert base_model(name) == variant.base
        # 唯一的例外是 `cvae_cb_pixel`：它是 2026-09-14 之前的主設定，沿用舊名才不必搬動任何 id
        assert name.startswith(variant.base + "_") or name == "cvae_cb_pixel"
        block = getattr(profile, variant.profile_field)
        # 每個覆寫的欄位都存在於對應的設定區塊，套用後得到的仍是合法設定
        replaced = replace(block, **dict(variant.overrides))
        for key, value in variant.overrides:
            assert getattr(replaced, key) == value
            assert getattr(block, key) != value, f"{name} 的 {key} 沒有真的改到"
    assert base_model("ddpm_unet_pixel") == "ddpm_unet_pixel"


def test_variant_networks_are_the_seeds_the_ablation_matrix_needs() -> None:
    """§6：消融矩陣要 35 個 (變體, 種子) 的 checkpoint——F-ema 與 E-lik 的五列三種子，其餘各一個種子。
    `cvae_cb_pixel` 的種子 1、2 是它還是 E 的主設定時訓練的，所以 §6 記的變體訓練是 33 次；`cvae_bern_pixel_gmm30` 不訓練。"""
    trained = [name for name, v in VARIANTS.items() if v.trained]
    assert len(trained) == 23
    assert VARIANTS["cvae_bern_pixel_gmm30"].trained is False
    runs = {(c.model, c.train_seed) for c in build_ablation_matrix() if c.model in trained}
    assert len(runs) == 35 and len(runs - {("cvae_cb_pixel", 1), ("cvae_cb_pixel", 2)}) == 33
    assert {name for name, _ in runs} == set(trained)
    # Phase 11 的預算探針與 Phase 17 的組合配方各在自己的表裡，名字的解析也認得它們（plan.md §4.8）
    # Phase 18 主資料集目錄的三個變體也是：自己的表，名字的解析認得
    from genlab.matrix import COMBINATION_MODELS, PRIMARY_VARIANTS

    assert set(known_models()) == (
        set(MODELS) | set(VARIANTS) | set(PILOT_VARIANTS) | set(COMBINATION_MODELS) | set(PRIMARY_VARIANTS))
    assert not set(COMBINATION_MODELS) & (set(MODELS) | set(VARIANTS) | set(PILOT_VARIANTS))
    assert not set(PRIMARY_VARIANTS) & (set(MODELS) | set(VARIANTS) | set(PILOT_VARIANTS) | set(COMBINATION_MODELS))


def test_c_cov_control_is_an_untrained_variant_of_c_link() -> None:
    """C-cov：`ae_prior_latent_k1` 不訓練、沿用 `ae_s0`，只把 gmm 的分量數換成 1（對角高斯），在 tau_main、三個種子各一格。"""
    from genlab.matrix import VARIANTS, build_ablation_matrix

    variant = VARIANTS["ae_prior_latent_k1"]
    assert variant.base == "ae_prior_latent" and variant.trained is False and dict(variant.overrides) == {"components": 1}
    ids = [c.cell_id for c in build_ablation_matrix() if c.model == "ae_prior_latent_k1"]
    assert ids == [f"ae_prior_latent_k1-gmm1-tau1.0-s{seed}" for seed in (0, 1, 2)]
