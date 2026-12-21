# cell id 文法與 §6 矩陣的測試。
"""cell id 是整個專案的主鍵，所以它必須可無歧義反解，且矩陣內不得碰撞。

碰撞的後果不是報錯而是靜默：在「永不覆寫」的規則下，第二個映到同一個 id 的設定
會被當成已完成而跳過，然後在表格裡繼承第一個設定的數字。

Phase 8 把文法推廣到三種旋鈕。最重要的一條測試是 `test_first_108_ids_are_frozen`：
Phase 6 的 108 格已經有 JSON 與生成集合，`build_matrix()` 的前 108 個位置永遠不能變。
"""

from __future__ import annotations

import math

import pytest

from genlab.config import default_profile
from genlab.matrix import (
    DIFFUSION_MODELS,
    KNOBS,
    MODELS,
    UNSHARPENED_KNOB_VALUE,
    ONE_SHOT_SAMPLERS,
    TRAIN_SEEDS,
    Cell,
    axis_of,
    build_matrix,
    cell_knob,
    format_knob_value,
    format_w,
    make_cell_id,
    parse_cell_id,
    unsharpened_knob_value,
)


def test_matrix_has_153_cells_of_which_108_are_diffusion() -> None:
    cells = build_matrix()
    assert len(cells) == 153
    assert len([c for c in cells if c.model in DIFFUSION_MODELS]) == 108


def test_first_108_ids_are_frozen() -> None:
    """Phase 6 的七族 108 格照原來的迴圈重寫一次，逐字比對 `build_matrix()` 的前 108 個 id。

    這些格位已經有 JSON 與生成集合；位置或 id 一變，`--missing`、`aggregate.py` 與
    `figures.py` 看到的就不再是同一批結果。Phase 8 的家族只能往後附加。
    """
    cfg = default_profile().evaluation
    expected: list[str] = []
    extra_steps = tuple(s for s in cfg.step_grid if s != 50)
    families = [
        ("ddpm_unet_pixel", "ancestral", (cfg.ancestral_steps,), cfg.w_grid),
        ("ddpm_unet_pixel", "ddim", (50,), cfg.w_grid),
        ("ddpm_unet_pixel", "ddim", extra_steps, (cfg.w_main,)),
        ("fm_unet_pixel", "euler", (50,), cfg.w_grid),
        ("fm_unet_pixel", "euler", extra_steps, (cfg.w_main,)),
        ("ddpm_unet_latent", "ancestral", (cfg.ancestral_steps,), cfg.w_grid),
        ("ddpm_dit_pixel", "ancestral", (cfg.ancestral_steps,), cfg.w_grid),
    ]
    for model, sampler, step_values, w_values in families:
        for steps in step_values:
            for w in w_values:
                for seed in (0, 1, 2):
                    expected.append(f"{model}-{sampler}{steps}-w{w:.1f}-s{seed}")
    assert [c.cell_id for c in build_matrix()[:108]] == expected
    assert expected[0] == "ddpm_unet_pixel-ancestral1000-w1.0-s0"
    assert expected[-1] == "ddpm_dit_pixel-ancestral1000-w8.0-s2"


def test_first_147_ids_are_frozen_and_phase_9_only_appends() -> None:
    """Phase 8 的 39 格照原來的迴圈重寫一次，逐字比對第 109 到 147 格；Phase 9 的 C-link 種子 1、2 只能接在最後。"""
    cfg = default_profile().evaluation
    expected: list[str] = []
    for tau in cfg.tau_grid:
        for seed in (0, 1, 2):
            expected.append(make_cell_id("cvae_bern_pixel", "prior", 1, tau, seed))
    expected += [make_cell_id("cvae_bern_pixel", "gmm", 1, cfg.tau_main, seed) for seed in (0, 1, 2)]
    for psi in cfg.psi_grid:
        for seed in (0, 1, 2):
            expected.append(make_cell_id("cgan_sn_pixel", "direct", 1, psi, seed))
    expected += [make_cell_id("cgan_mlp2014_pixel", "direct", 1, cfg.psi_main, seed) for seed in (0, 1, 2)]
    expected += [make_cell_id("ae_prior_latent", sampler, 1, cfg.tau_main, 0) for sampler in ("prior", "gauss", "gmm")]
    cells = build_matrix()
    assert [c.cell_id for c in cells[108:147]] == expected
    assert [c.cell_id for c in cells[147:]] == [
        f"ae_prior_latent-{sampler}1-tau1.0-s{seed}" for seed in (1, 2) for sampler in ("prior", "gauss", "gmm")
    ]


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
    # Phase 8：E 的 τ 掃描 15 + GMM 先驗 3、F 的 ψ 掃描 15、F0 3；C-link 三種先驗各 3（Phase 9 補種子 1、2）
    assert counts[("cvae_bern_pixel", "prior")] == 15
    assert counts[("cvae_bern_pixel", "gmm")] == 3
    assert counts[("cgan_sn_pixel", "direct")] == 15
    assert counts[("cgan_mlp2014_pixel", "direct")] == 3
    assert counts[("ae_prior_latent", "prior")] == 3
    assert counts[("ae_prior_latent", "gauss")] == 3
    assert counts[("ae_prior_latent", "gmm")] == 3
    assert len(counts) == 12


def test_all_models_and_seeds_appear() -> None:
    cells = build_matrix()
    assert {c.model for c in cells} == set(MODELS)
    assert {c.train_seed for c in cells} == set(TRAIN_SEEDS)


def test_axis_assignment() -> None:
    """每個 (模型, 取樣器) 落在換掉那個元件的軸向上，變體繼承基底的軸向；不在任何矩陣裡的組合必須報錯，不能默默給一個軸向。"""
    assert axis_of("ddpm_unet_pixel", "ancestral") == "baseline"
    assert axis_of("ddpm_unet_pixel", "ddim") == "A"
    assert axis_of("fm_unet_pixel", "euler") == "B"
    assert axis_of("ddpm_unet_latent", "ancestral") == "C"
    assert axis_of("ddpm_dit_pixel", "ancestral") == "D"
    assert axis_of("cvae_bern_pixel", "prior") == "E"
    assert axis_of("cvae_bern_pixel", "gmm") == "E"
    assert axis_of("cgan_sn_pixel", "direct") == "F"
    assert axis_of("cgan_mlp2014_pixel", "direct") == "F0"
    assert axis_of("ae_prior_latent", "gauss") == "C-link"
    # 變體繼承基底的 axis
    assert axis_of("cvae_bern_pixel_dz2", "prior") == "E"
    assert axis_of("cgan_sn_pixel_noema", "direct") == "F"
    # Phase 11 的先導讓潛空間與 DiT 的權重也走 DDIM，軸向仍由換掉的東西決定（plan.md §4.8）
    assert axis_of("ddpm_unet_latent", "ddim") == "C"
    assert axis_of("ddpm_dit_pixel", "ddim") == "D"
    with pytest.raises(ValueError):
        axis_of("fm_unet_pixel", "ddim")  # 不在任何矩陣裡的組合：速度模型沒有 DDIM
    with pytest.raises(ValueError):
        axis_of("cgan_sn_pixel", "prior")  # GAN 沒有先驗取樣器


def test_cell_id_shape() -> None:
    assert make_cell_id("ddpm_unet_pixel", "ancestral", 1000, 2.0, 0) == "ddpm_unet_pixel-ancestral1000-w2.0-s0"
    assert make_cell_id("fm_unet_pixel", "euler", 50, 1.0, 2) == "fm_unet_pixel-euler50-w1.0-s2"


def test_new_cell_ids_match_section_4_8() -> None:
    """plan.md §4.8 列出的 Phase 8 示例 id。"""
    assert Cell.of("cvae_bern_pixel", "prior", 1, "tau", 1.0, 0).cell_id == "cvae_bern_pixel-prior1-tau1.0-s0"
    assert Cell.of("cvae_bern_pixel", "gmm", 1, "tau", 1.0, 1).cell_id == "cvae_bern_pixel-gmm1-tau1.0-s1"
    assert Cell.of("cgan_sn_pixel", "direct", 1, "psi", math.inf, 1).cell_id == "cgan_sn_pixel-direct1-psiinf-s1"
    assert (
        Cell.of("cgan_mlp2014_pixel", "direct", 1, "psi", math.inf, 2).cell_id
        == "cgan_mlp2014_pixel-direct1-psiinf-s2"
    )
    assert Cell.of("ae_prior_latent", "gauss", 1, "tau", 1.0, 0).cell_id == "ae_prior_latent-gauss1-tau1.0-s0"
    assert Cell.of("cgan_sn_pixel", "direct", 1, "psi", 0.5, 0).cell_id == "cgan_sn_pixel-direct1-psi0.5-s0"


def test_knob_round_trip_including_infinity() -> None:
    for cell_id, knob, value in [
        ("cvae_bern_pixel-prior1-tau0.7-s2", "tau", 0.7),
        ("cvae_bern_pixel-prior1-tau0.85-s1", "tau", 0.85),
        ("cgan_sn_pixel-direct1-psiinf-s0", "psi", math.inf),
        ("cgan_sn_pixel-direct1-psi2.0-s1", "psi", 2.0),
        ("ddpm_unet_pixel-ddim50-w2.0-s0", "w", 2.0),
        ("cvae_bern_pixel_dz200-prior1-tau1.0-s0", "tau", 1.0),
    ]:
        cell = parse_cell_id(cell_id)
        assert (cell.knob, cell.value) == (knob, value)
        assert cell.cell_id == cell_id
        assert cell_knob({"cell_id": cell_id}) == (knob, value)
    # w 格位的兩個欄位一致；非 w 格位的 w 是 None
    w_cell = parse_cell_id("ddpm_unet_pixel-ddim50-w2.0-s0")
    assert w_cell.w == 2.0 and w_cell.knob_value == 2.0 and w_cell.knob_value_json == 2.0
    psi_cell = parse_cell_id("cgan_sn_pixel-direct1-psiinf-s0")
    assert psi_cell.w is None and psi_cell.knob_value_json is None


def test_cell_knob_falls_back_to_the_cell_id_without_knob_keys() -> None:
    """MNIST 主矩陣最早的 108 份 JSON 沒有 `knob`／`knob_value` 鍵（JSON 永不覆寫），讀取時一律由 `cell_id` 反解。"""
    assert cell_knob({"cell_id": "ddpm_unet_pixel-ancestral1000-w2.0-s0", "w": 2.0}) == ("w", 2.0)
    assert cell_knob({"cell_id": "cgan_sn_pixel-direct1-psiinf-s2", "knob_value": None}) == ("psi", math.inf)


def test_format_knob_value_uses_the_shortest_exact_representation() -> None:
    """一位小數優先（108 個舊 id 不變），一位印不出來才用兩位，再印不出來就拒絕。

    2.125 印成兩位會變成 "2.12"，於是與 w = 2.12 的格位碰撞並被靜默跳過。
    """
    assert format_w(2.0) == "2.0"
    assert format_w(1.5) == "1.5"
    assert format_knob_value(1.2) == "1.2"
    assert format_knob_value(0.85) == "0.85"
    assert format_knob_value(2.25) == "2.25"
    assert format_knob_value(math.inf) == "inf"
    with pytest.raises(ValueError):
        format_w(2.125)
    with pytest.raises(ValueError):
        format_knob_value(1.0 / 3.0)


def test_tau_grid_is_representable() -> None:
    """§4.9 的 tau_grid 有 0.85：一位小數表示不了它，這正是文法允許第二位小數的原因。"""
    cfg = default_profile().evaluation
    ids = [Cell.of("cvae_bern_pixel", "prior", 1, "tau", tau, 0).cell_id for tau in cfg.tau_grid]
    assert ids == [
        "cvae_bern_pixel-prior1-tau0.5-s0",
        "cvae_bern_pixel-prior1-tau0.7-s0",
        "cvae_bern_pixel-prior1-tau0.85-s0",
        "cvae_bern_pixel-prior1-tau1.0-s0",
        "cvae_bern_pixel-prior1-tau1.2-s0",
    ]
    assert [parse_cell_id(i).value for i in ids] == list(cfg.tau_grid)


def test_parse_rejects_malformed_ids() -> None:
    for bad in [
        "ddpm_unet_pixel-ancestral-w2.0-s0",   # 缺步數
        "unknown_model-ddim50-w2.0-s0",        # 模型不在清單內
        "ddpm_unet_pixel-sde50-w2.0-s0",       # 取樣器不在清單內
        "ddpm_unet_pixel-ddim50-w2.0",         # 缺訓練種子
        "cvae_bern_pixel-prior1-w1.0-s0",        # 旋鈕與取樣器不符
        "cvae_bern_pixel-prior2-tau1.0-s0",      # 一次前向的取樣器 steps 必須是 1
        "cvae_bern_pixel-prior1-tauinf-s0",      # 無限大只有 psi 可以用
        "ddpm_unet_pixel-ddim50-psi2.0-s0",    # 擴散取樣器的旋鈕是 w
    ]:
        with pytest.raises(ValueError):
            parse_cell_id(bad)


def test_cell_constructor_rejects_inconsistent_knob_fields() -> None:
    with pytest.raises(ValueError):
        Cell("cvae_bern_pixel", "prior", 1, 1.0, 0)  # 非 w 旋鈕卻給了 w
    with pytest.raises(ValueError):
        Cell("cvae_bern_pixel", "prior", 1, None, 0, knob="tau")  # 少了 knob_value
    with pytest.raises(ValueError):
        Cell("cvae_bern_pixel", "prior", 1, 1.0, 0, knob="tau", knob_value=1.0)  # 兩個都給


def test_nfe_accounts_for_guidance_and_one_shot_samplers() -> None:
    # w = 1 是純條件生成，那一次雙倍前向可以省掉（§4.2）。
    assert Cell("ddpm_unet_pixel", "ddim", 50, 1.0, 0).nfe == 50
    assert Cell("ddpm_unet_pixel", "ddim", 50, 2.0, 0).nfe == 100
    assert Cell("ddpm_unet_pixel", "ancestral", 1000, 2.0, 0).nfe == 2000
    # 一次前向的取樣器沒有 guidance，NFE 恆為 1（§4.6）
    assert Cell.of("cgan_sn_pixel", "direct", 1, "psi", 2.0, 0).nfe == 1
    assert Cell.of("cgan_sn_pixel", "direct", 1, "psi", math.inf, 0).nfe == 1
    assert Cell.of("cvae_bern_pixel", "gmm", 1, "tau", 1.0, 0).nfe == 1
    assert all(c.nfe == 1 for c in build_matrix() if c.sampler in ONE_SHOT_SAMPLERS)


def test_w_main_cells_exist_for_every_axis() -> None:
    cfg = default_profile().evaluation
    main_cells = [c for c in build_matrix() if c.w == cfg.w_main]
    axes = {c.axis for c in main_cells}
    assert axes == {"baseline", "A", "B", "C", "D"}


def test_is_main_covers_every_axis_of_the_matrix() -> None:
    """每個 axis 都有旋鈕主值的格位：主表、`memorization.nearest`、V1／V11／V12 靠它選格。"""
    cfg = default_profile().evaluation
    main_cells = [c for c in build_matrix() if c.is_main(cfg)]
    assert {c.axis for c in main_cells} == {"baseline", "A", "B", "C", "D", "E", "F", "F0", "C-link"}
    # ψ = ∞ 是 F 的主值
    f_main = [c for c in main_cells if c.model == "cgan_sn_pixel"]
    assert len(f_main) == 3 and all(math.isinf(c.value) for c in f_main)


def test_unsharpened_knob_value_is_the_identity_of_each_knob() -> None:
    """§4.2：w = 1 不做 CFG、τ = 1 是模型自己的先驗、ψ = ∞ 不截斷——三個家族的未銳利化操作點。"""
    assert unsharpened_knob_value("w") == 1.0
    assert unsharpened_knob_value("tau") == 1.0
    assert unsharpened_knob_value("psi") == math.inf
    assert set(UNSHARPENED_KNOB_VALUE) == set(KNOBS)
