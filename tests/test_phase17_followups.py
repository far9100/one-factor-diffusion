# Phase 17：軸向 B 的積分器、變因組合（plan.md §4.7 第 9 項、§5 Phase 17、§6）。
"""這一組測試守三件事。

一、矩陣仍然只往後擴充：Phase 13 到 16 的 156 格已經評估過，id 與位置都不能動；Phase 17 的格位接在後面。

二、判讀準則照 plan.md 寫的算。門檻的通式在 Σc² = 2 時必須等於既有的 MRD——兩個函式給出不同的數字，同一份資料就會有
兩種「可分辨」；積分器的三種結局由 (Heun − Euler 的配對差, 它的門檻, Heun − DDIM, MRD) 四個數決定，沒有別的輸入。

三、新的表與圖只在主資料集目錄出現。其他目錄的矩陣裡沒有 Heun，所以 `write_integrator_tables` 什麼都不寫、F12 不畫。
"""

from __future__ import annotations

import csv
import math

import pytest

from conftest import load_script
from genlab.config import cifar10_profile, get_profile
from genlab.matrix import (
    MODEL_CALLS_PER_STEP,
    TRAIN_SEEDS,
    build_cifar10_primary_matrix,
    build_cifar10_study_matrix,
    build_main_matrix,
    build_pilot_matrix,
)
from test_phase15_families import PHASE13_14_IDS, PHASE15_IDS, _write_cell
from test_phase16_grids import PHASE16_END, PHASE16_IDS, primary_dir  # noqa: F401  (primary_dir 是 fixture)

# Phase 17 的 A：Heun 12 格（步數在外圈、種子在內圈），再接 w = 1 的對照 9 格
INTEGRATOR_IDS = (
    [f"fm_unet_pixel-heun{steps}-w2.0-s{seed}" for steps in (5, 10, 25, 50) for seed in TRAIN_SEEDS]
    + [f"{model}-{sampler}-w1.0-s{seed}"
       for model, sampler in (("ddpm_unet_pixel", "ddim10"), ("fm_unet_pixel", "euler10"), ("fm_unet_pixel", "heun5"))
       for seed in TRAIN_SEEDS]
)
INTEGRATOR_END = PHASE16_END + len(INTEGRATOR_IDS)
# Phase 17 結束時矩陣的長度；之後的各期只往後接
PHASE17_END = 246


def _primary_cells():
    return build_cifar10_primary_matrix(get_profile(False).evaluation)


def test_the_first_156_cells_are_those_of_phases_13_to_16(primary_dir) -> None:  # noqa: F811
    cells = _primary_cells()
    assert [c.cell_id for c in cells[:PHASE16_END]] == PHASE13_14_IDS + PHASE15_IDS + PHASE16_IDS
    assert len({c.cell_id for c in cells}) == len(cells)


def test_phase17_appends_the_integrator_cells(primary_dir) -> None:  # noqa: F811
    """Heun 的步數是步數網格的一半，所以每一格的 NFE 都等於一個既有的 Euler 格位與一個既有的 DDIM 格位。"""
    cells = _primary_cells()
    added = cells[PHASE16_END:INTEGRATOR_END]
    assert [c.cell_id for c in added] == INTEGRATOR_IDS
    assert {(c.model, c.sampler): c.axis for c in added} == {
        ("fm_unet_pixel", "heun"): "B", ("fm_unet_pixel", "euler"): "B", ("ddpm_unet_pixel", "ddim"): "A",
    }
    by_id = {c.cell_id: c for c in cells}
    assert MODEL_CALLS_PER_STEP["heun"] == MODEL_CALLS_PER_STEP["midpoint"] == 2  # Phase 18 另加了兩個二階的取樣器
    for heun_steps in (5, 10, 25, 50):
        nfe = by_id[f"fm_unet_pixel-heun{heun_steps}-w2.0-s0"].nfe
        assert nfe == 4 * heun_steps
        assert nfe == by_id[f"fm_unet_pixel-euler{2 * heun_steps}-w2.0-s0"].nfe
        assert nfe == by_id[f"ddpm_unet_pixel-ddim{2 * heun_steps}-w2.0-s0"].nfe
    # w = 1 的對照：沒有引導，三個取樣器都是 10 次呼叫
    assert {by_id[i].nfe for i in INTEGRATOR_IDS[12:]} == {10}
    # 對照格位不是旋鈕主值的格位，所以不記最近鄰配對（§4.7 第 4 項）
    evaluation = get_profile(False).evaluation
    assert not any(by_id[i].is_main(evaluation) for i in INTEGRATOR_IDS[12:])


def test_no_other_matrix_gains_a_heun_cell() -> None:
    """MNIST 的主矩陣、先導與 Phase 12 的研究矩陣一格都沒有變（153、22、150）。"""
    for cells, count in (
        (build_main_matrix(), 153),
        (build_pilot_matrix(cifar10_profile().evaluation), 22),
        (build_cifar10_study_matrix(cifar10_profile(2, 12).evaluation), 150),
    ):
        assert len(cells) == count
        assert not any(c.sampler in ("heun", "midpoint") for c in cells)


def test_the_contrast_threshold_reduces_to_the_mrd() -> None:
    """Σc² = 2 就是 §4.7 第 8 項的 MRD；2×2 的交互作用是它的 √2 倍，三者合一對加成預測的殘差是 2 倍，配對差的平均是 1/√2 倍。"""
    aggregate = load_script("aggregate")
    for std, n, dof in ((0.34, 3, 14), (0.52, 3, 16), (1.0, 3, 4), (0.2, 3, 36)):
        mrd = aggregate.minimum_resolvable_difference(std, n, dof)
        assert aggregate.contrast_threshold(std, n, dof, (1.0, -1.0)) == pytest.approx(mrd)
        assert aggregate.contrast_threshold(std, n, dof, (1.0, -1.0, -1.0, 1.0)) == pytest.approx(math.sqrt(2) * mrd)
        assert aggregate.contrast_threshold(std, n, dof, (1.0, -1.0, -1.0, -1.0, 2.0)) == pytest.approx(2 * mrd)
        assert aggregate.contrast_threshold(std, n, dof, (1.0,)) == pytest.approx(mrd / math.sqrt(2))
    # 已知答案：t(0.975, 8) = 2.306
    assert aggregate.contrast_threshold(0.3, 3, 8, (1.0,)) == pytest.approx(2.306 * 0.3 / math.sqrt(3))
    assert aggregate.contrast_threshold(None, 3, 8, (1.0,)) is None
    assert aggregate.contrast_threshold(0.3, 1, 8, (1.0,)) is None
    assert aggregate.contrast_threshold(0.3, 3, 0, (1.0,)) is None


def test_pooled_std_matches_the_formula() -> None:
    aggregate = load_script("aggregate")
    std, dof = aggregate.pooled_std([[1.0, 2.0, 3.0], [10.0, 10.0, 13.0], [5.0], []])
    # 第一組離均差平方和 2、第二組 6，自由度各 2；只有一個值的組不算
    assert dof == 4 and std == pytest.approx(math.sqrt(8 / 4))
    assert aggregate.pooled_std([[1.0], []]) == (None, 0)


def test_the_integrator_outcome_follows_the_rule() -> None:
    """(Heun − Euler, 配對門檻, Heun − DDIM, MRD) → 結局。配對差剛好等於門檻不算超過；任何一個數缺了就是未定。"""
    outcome = load_script("aggregate").integrator_outcome
    assert outcome(1.4, 0.3, -0.1, 0.9) == "closed"
    assert outcome(1.4, 0.3, 0.9, 0.9) == "closed"
    assert outcome(0.6, 0.3, -1.0, 0.9) == "partly"
    assert outcome(0.3, 0.3, 0.0, 0.9) == "not_closed"
    assert outcome(-0.5, 0.3, -2.0, 0.9) == "not_closed"
    assert outcome(None, 0.3, 0.0, 0.9) == "undetermined"
    assert outcome(1.0, None, 0.0, 0.9) == "undetermined"


def _write_integrator_cells(directory, *, heun_lift: float) -> None:
    """整個矩陣的合成格位；步數比較那幾格的 TSTR 由這裡決定。

    w = 2：DDIM 在 NFE 20／40／100／200 是 0.62／0.66／0.68／0.69，Euler 在 NFE 20 低 2 pp、其餘相同；
    Heun 在 NFE 20 比 Euler 高 `heun_lift`（逐種子差一點，配對差才有標準差），其餘與 Euler 相同。
    中點法在每個 NFE 都與 DDIM 相同（NFE 20 上逐種子差一點），所以它在 NFE 20 比 Euler 高 2 pp：依準則是「補上」。
    """
    ddim = {20: 0.62, 40: 0.66, 100: 0.68, 200: 0.69}
    jitter = (-0.0005, 0.0, 0.0005)
    for cell in _primary_cells():
        seed_term = 0.004 * cell.train_seed
        tstr = 0.60 + 0.006 * cell.train_seed
        if cell.w == 2.0 and cell.nfe in ddim and (cell.model, cell.sampler) in (
            ("ddpm_unet_pixel", "ddim"), ("fm_unet_pixel", "euler"), ("fm_unet_pixel", "heun"), ("fm_unet_pixel", "midpoint"),
        ):
            euler = ddim[cell.nfe] - (0.02 if cell.nfe == 20 else 0.0)
            if cell.sampler == "ddim":
                tstr = ddim[cell.nfe] + seed_term
            elif cell.sampler == "euler":
                tstr = euler + seed_term
            elif cell.sampler == "midpoint":
                tstr = ddim[cell.nfe] + seed_term + (jitter[cell.train_seed] if cell.nfe == 20 else 0.0)
            else:
                tstr = euler + seed_term + (heun_lift + jitter[cell.train_seed] if cell.nfe == 20 else 0.0)
        _write_cell(directory, cell, tstr=tstr)


@pytest.mark.parametrize("heun_lift, expected", [(0.019, "補上"), (0.0, "沒有補上"), (0.008, "部分")])
def test_the_integrator_table_states_the_outcome(primary_dir, heun_lift: float, expected: str) -> None:  # noqa: F811
    """合成的三種情形各給出規則說的結局；NFE 最多的那一點 Heun 與 Euler 相同，檢核通過。"""
    aggregate = load_script("aggregate")
    _write_integrator_cells(primary_dir, heun_lift=heun_lift)
    cells = aggregate.load_cells()
    summary = aggregate.integrator_summary(cells, 2.0)
    heun = summary["samplers"]["Heun"]
    tstr = heun["metrics"]["TSTR (pp)"]
    assert summary["nfe"] == [20, 40, 100, 200] and heun["primary_nfe"] == 20 and heun["check_nfe"] == 200
    assert summary["euler_minus_ddim"]["TSTR (pp)"][20] == pytest.approx(-2.0)
    assert tstr["points"][20]["minus_euler"] == pytest.approx(100 * heun_lift)
    assert len(tstr["points"][20]["paired"]) == 3
    # 配對差只在 NFE 20 有離散（±0.05 pp），四個點合併：√(2·0.05² / 8)，自由度 8
    assert tstr["paired_dof"] == 8 and tstr["paired_std"] == pytest.approx(math.sqrt(2 * 0.05**2 / 8))
    # 每一組的種子標準差都是 0.4 pp 上下，十二組合併，自由度 24
    assert tstr["pooled_dof"] == 24 and tstr["pooled_std"] == pytest.approx(0.4, abs=0.02)
    assert tstr["mrd"] == pytest.approx(aggregate.minimum_resolvable_difference(tstr["pooled_std"], 3, 24))
    assert heun["check_passed"] is True and tstr["wide"] == []
    # 中點法各自判讀：它的門檻只合併 DDIM、Euler 與它自己的十二組，Heun 那幾組不在裡面
    midpoint = summary["samplers"]["Midpoint"]
    assert midpoint["outcome"] == "closed" and midpoint["check_passed"] is True
    assert midpoint["metrics"]["TSTR (pp)"]["pooled_dof"] == 24 and midpoint["metrics"]["TSTR (pp)"]["paired_dof"] == 8
    assert midpoint["metrics"]["TSTR (pp)"]["points"][20]["minus_euler"] == pytest.approx(2.0)
    assert midpoint["metrics"]["TSTR (pp)"]["points"][20]["minus_ddim"] == pytest.approx(0.0, abs=1e-9)

    md_path, csv_path = aggregate.write_integrator_tables(cells)
    text = md_path.read_text(encoding="utf-8")
    main = text[text.index("## w = 2"):text.index("## w = 1")]
    assert f"Heun：主要的點是 NFE 20（最少的那一點）：**{expected}" in main and "檢核（NFE 200 上 Heun 與 Euler 應在 MRD 內）：通過" in main
    assert "Midpoint：主要的點是 NFE 20（最少的那一點）：**補上" in main and "檢核（NFE 200 上 Midpoint 與 Euler 應在 MRD 內）：通過" in main
    # 「部分」要連方向一起寫：合成的 Heun 在 heun_lift = 0.008 時比 DDIM 低 1.2 pp；其他結局不寫方向
    assert ("方向：Heun 低於 DDIM 1.20 pp。" in main) == (expected == "部分") and "方向：Midpoint" not in main
    assert "## w = 1" in text and "Heun：主要的點是 NFE 10" in text and "Midpoint：主要的點是 NFE 10" in text
    assert "最後一步的修正因此落在 t = 1" in text  # Heun 那幾列量到的不只是積分階數，表上要寫
    assert "MNIST" not in text
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    heun20 = [r for r in rows if (r["w"], r["nfe"], r["metric"], r["sampler"]) == ("2.0", "20", "TSTR (pp)", "Heun")]
    assert len(heun20) == 1 and heun20[0]["n_seeds"] == "3"
    assert float(heun20[0]["minus_euler"]) == pytest.approx(100 * heun_lift)
    assert {r["sampler"] for r in rows} == {"DDIM", "Euler", "Heun", "Midpoint"}
    assert all(r["minus_euler"] == "" for r in rows if r["sampler"] in ("DDIM", "Euler"))

    record = aggregate.make_f12(cells)
    assert record["figure_id"] == "F12" and (primary_dir / "figures" / record["file"]).exists()
    assert "F12" in aggregate.F_SERIES_IDS and aggregate.make_f12 in aggregate.F_SERIES
    assert "MNIST" not in record["caption"]


def test_the_integrator_outputs_exist_only_in_the_primary_directory(tmp_path, monkeypatch) -> None:
    """倉庫根目錄（MNIST）沒有標記檔：即使有人把 Heun 的格位放進去，也不寫表、不畫 F12。"""
    monkeypatch.chdir(tmp_path)
    aggregate = load_script("aggregate")
    assert not aggregate.is_primary_directory()
    fake = [{"model": "fm_unet_pixel", "sampler": "heun", "steps": 5, "w": 2.0, "train_seed": 0, "valid": True,
             "efficiency": {"nfe": 20}, "tstr": {"accuracy": 0.6}, "features": {"fd": 5.0, "prdc": {"coverage": 0.9}}}]
    assert aggregate.write_integrator_tables(fake) == ()
    assert aggregate.make_f12(fake) is None
    assert not (tmp_path / "results").exists() and not (tmp_path / "figures").exists()


# --------------------------------------------------------------------------------------
# B：變因的組合
# --------------------------------------------------------------------------------------

COMBINATION_FAMILIES = (("fm_unet_latent", "euler"), ("ddpm_dit_latent", "ddim"), ("fm_dit_latent", "euler"))
COMBINATION_IDS = [
    f"{model}-{sampler}50-w{w}-s{seed}"
    for model, sampler in COMBINATION_FAMILIES for w in ("1.0", "1.5", "2.0", "3.0", "5.0", "8.0") for seed in TRAIN_SEEDS
]
COMBINATION_END = INTEGRATOR_END + len(COMBINATION_IDS)
# 中點法的 15 格接在最後：四個步數在 w = 2，再來是 5 步在 w = 1
MIDPOINT_IDS = (
    [f"fm_unet_pixel-midpoint{steps}-w2.0-s{seed}" for steps in (5, 10, 25, 50) for seed in TRAIN_SEEDS]
    + [f"fm_unet_pixel-midpoint5-w1.0-s{seed}" for seed in TRAIN_SEEDS]
)


def test_phase17_appends_the_combination_cells(primary_dir) -> None:  # noqa: F811
    """三個組合配方各在 50 步的確定性取樣器上掃整個 w 網格；1000 步的取樣器不跑（§4.9 Phase 17 第 2 點）。共 231 格。"""
    cells = _primary_cells()
    added = cells[INTEGRATOR_END:COMBINATION_END]
    assert [c.cell_id for c in added] == COMBINATION_IDS and COMBINATION_END == 231
    assert {(c.model, c.sampler): c.axis for c in added} == {
        ("fm_unet_latent", "euler"): "BC", ("ddpm_dit_latent", "ddim"): "CD", ("fm_dit_latent", "euler"): "BCD",
    }
    assert all(c.steps == 50 and c.nfe == (50 if c.w == 1.0 else 100) for c in added)


def test_phase17_appends_the_midpoint_cells_last(primary_dir) -> None:  # noqa: F811
    """Heun 的備案（作者 2026-10-06 核准）：同樣的步數與 w，接在 Phase 17 的最後，到第 246 格；NFE 與 Heun、Euler、DDIM 的對應格位相同。

    Phase 18 的格位接在這 246 格之後（`tests/test_phase18_samplers.py`），所以這裡只看前 246 格。
    """
    cells = _primary_cells()
    assert [c.cell_id for c in cells[COMBINATION_END:PHASE17_END]] == MIDPOINT_IDS and PHASE17_END == 246 <= len(cells)
    assert {c.axis for c in cells[COMBINATION_END:PHASE17_END]} == {"B"}
    by_id = {c.cell_id: c for c in cells}
    for steps in (5, 10, 25, 50):
        assert by_id[f"fm_unet_pixel-midpoint{steps}-w2.0-s0"].nfe == by_id[f"fm_unet_pixel-heun{steps}-w2.0-s0"].nfe == 4 * steps
    assert by_id["fm_unet_pixel-midpoint5-w1.0-s0"].nfe == by_id["fm_unet_pixel-euler10-w1.0-s0"].nfe == 10
    # 前面每一段的位置都沒有動
    assert [c.cell_id for c in cells[PHASE16_END:INTEGRATOR_END]] == INTEGRATOR_IDS


def test_the_combination_recipes_live_in_their_own_table() -> None:
    """名字的解析認得它們，但早先各期釘住的清單一個都沒有變（plan.md §4.8）。"""
    from genlab import registry
    from genlab.matrix import AXIS_BY_MODEL_SAMPLER, COMBINATION_MODELS, DIFFUSION_MODELS, MODELS, base_model, known_models

    assert COMBINATION_MODELS == ("fm_unet_latent", "ddpm_dit_latent", "fm_dit_latent")
    assert set(COMBINATION_MODELS) <= set(known_models()) and not set(COMBINATION_MODELS) & set(MODELS)
    assert all(base_model(name) == name for name in COMBINATION_MODELS)
    assert DIFFUSION_MODELS == ("ddpm_unet_pixel", "fm_unet_pixel", "ddpm_unet_latent", "ddpm_dit_pixel")
    assert not any(model in COMBINATION_MODELS for model, _ in AXIS_BY_MODEL_SAMPLER)
    assert len(registry.trained_recipes()) == 30 and not set(COMBINATION_MODELS) & set(registry.trained_recipes())
    assert set(registry.protocol_cells()) == set(MODELS)
    assert registry.flow_models() == ("fm_unet_pixel",)
    described = {name: (registry.spec(name).objective, registry.spec(name).backbone, registry.spec(name).space)
                 for name in COMBINATION_MODELS}
    assert described == {
        "fm_unet_latent": ("velocity", "unet", "latent"),
        "ddpm_dit_latent": ("eps", "dit", "latent"),
        "fm_dit_latent": ("velocity", "dit", "latent"),
    }
    assert all(registry.spec(name).pixel_transform == "decode_latent" for name in COMBINATION_MODELS)
    assert registry.spec("fm_unet_latent").samplers == ("euler",) and "ddim" in registry.spec("ddpm_dit_latent").samplers
    # 既有模型的骨幹欄位；變體沿用基底的
    assert registry.spec("ddpm_dit_pixel").backbone == "dit" and registry.spec("ddpm_dit_pixel_b2").backbone == "dit"
    assert registry.spec("ddpm_unet_latent").backbone == "unet" and registry.spec("cgan_sn_pixel").backbone is None


def test_the_registry_builds_the_network_the_name_says() -> None:
    """骨幹與空間問 spec。這條測試檢查建出來的網路的**形狀設定**，不只是權重的形狀：

    patch 1 的潛空間 DiT 與像素 DiT 每一個權重的形狀都相同（token 維度都是 12，位置嵌入不存檔），
    所以把潛空間的權重載進一個像素的 DiT，`load_state_dict` 不會報錯——網路建錯了只有這裡看得出來。
    """
    from genlab import registry
    from genlab.config import LATENT_DIT_PATCH_SIZE, cifar10_primary_profile
    from genlab.eval.efficiency import parameter_count
    from genlab.nn.dit import DiT
    from genlab.nn.unet import UNet

    profile = cifar10_primary_profile()
    latent_unet = registry.build_network("ddpm_unet_latent", profile)
    for name in ("ddpm_dit_latent", "fm_dit_latent"):
        for prepared in (profile, registry.config_for(name, profile)):  # 不論呼叫端有沒有先過 config_for
            net = registry.build_network(name, prepared)
            assert isinstance(net, DiT)
            assert (net.config.image_size, net.config.in_channels, net.config.patch_size) == (8, 12, LATENT_DIT_PATCH_SIZE) == (8, 12, 1)
            assert net.pos_embed.shape[1] == 64
        # §4.4 的 ±10 %，對象是潛空間的 U-Net
        assert abs(parameter_count(net) / parameter_count(latent_unet) - 1.0) < 0.10
    assert registry.config_for("ddpm_dit_latent", profile).dit.patch_size == 1 and profile.dit.patch_size == 2
    assert registry.config_for("fm_unet_latent", profile) is profile

    pixel_dit = registry.build_network("ddpm_dit_pixel", profile)
    latent_dit = registry.build_network("ddpm_dit_latent", profile)
    assert {k: v.shape for k, v in pixel_dit.state_dict().items()} == {k: v.shape for k, v in latent_dit.state_dict().items()}
    assert pixel_dit.pos_embed.shape[1] == 256 != latent_dit.pos_embed.shape[1]

    fm_latent = registry.build_network("fm_unet_latent", profile)
    assert isinstance(fm_latent, UNet) and fm_latent.config.in_channels == 12
    assert {k: v.shape for k, v in fm_latent.state_dict().items()} == {k: v.shape for k, v in latent_unet.state_dict().items()}
    # Phase 11 的預算探針仍是像素的 DiT
    assert registry.build_network("ddpm_dit_pixel_b2", profile).config.patch_size == 2


def test_the_latent_velocity_loss_is_encode_then_drop_then_flow_loss() -> None:
    """潛空間的速度模型用 `flow_loss`，不是 ε 損失：與手寫的「編碼、丟標籤、`flow_loss`」逐位元相同，也與潛空間的 ε 損失不同。"""
    import torch

    from genlab import registry
    from genlab.config import smoke_profile
    from genlab.diffusion.cfg import drop_labels
    from genlab.diffusion.flow import flow_loss
    from genlab.diffusion.schedule import NoiseSchedule

    profile = smoke_profile()
    shape = (profile.ae.z_channels, profile.ae.image_size // 4, profile.ae.image_size // 4)

    class Wrapper:
        def encode(self, images, *, sample=True, generator=None):  # noqa: ANN001, ANN202
            return torch.randn(images.shape[0], *shape, generator=generator)

    torch.manual_seed(0)
    net = registry.build_network("fm_unet_latent", profile)
    with torch.no_grad():  # 新建的網路輸出層是零；擾動一下，損失才看得出目標的差別
        for parameter in net.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    images = torch.randn(8, *profile.data.image_shape)
    labels = torch.arange(8) % 10
    null_index = profile.unet.num_classes

    loss_fn = registry.training_loss_fn("fm_unet_latent", profile, wrapper=Wrapper())  # 速度模型不需要 schedule
    got = loss_fn(net, images, labels, torch.Generator().manual_seed(5))
    generator = torch.Generator().manual_seed(5)
    latents = Wrapper().encode(images, sample=True, generator=generator)
    expected = flow_loss(net, latents, drop_labels(labels, profile.train.p_uncond, null_index, generator), generator)
    assert float(got) == float(expected)

    schedule = NoiseSchedule(profile.schedule, device="cpu")
    eps_loss = registry.training_loss_fn("ddpm_unet_latent", profile, schedule=schedule, wrapper=Wrapper())
    assert float(eps_loss(net, images, labels, torch.Generator().manual_seed(5))) != float(got)
    with pytest.raises(ValueError):
        registry.training_loss_fn("ddpm_dit_latent", profile, wrapper=Wrapper())  # ε 模型要 schedule
    with pytest.raises(ValueError):
        registry.training_loss_fn("fm_dit_latent", profile, schedule=schedule)  # 潛空間要自編碼器


def test_train_refuses_a_combination_recipe_outside_the_primary_directory(tmp_path, monkeypatch) -> None:
    """沒有標記檔的目錄是 MNIST：在那裡訓練組合配方會多出一份追蹤中的訓練摘要，所以直接拒絕（冒煙除外）。"""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["train.py", "--model", "fm_dit_latent", "--train-seed", "0"])
    with pytest.raises(SystemExit) as raised:
        load_script("train").main()
    assert "runs/cifar10_primary" in str(raised.value)
    assert not (tmp_path / "results").exists() and not (tmp_path / "checkpoints").exists()


def test_the_contrasts_are_the_ones_the_seven_corners_allow() -> None:
    """九個單一效果（每個變因三個情境）、三個交互作用（每一對變因各一個）、一個五個角的殘差；缺的那個角讓其餘的都算不出來。"""
    aggregate = load_script("aggregate")
    corners = aggregate.combination_corners()
    assert len(corners) == 7 and ("velocity", "dit", "pixel") not in corners
    assert corners[("velocity", "dit", "latent")]["model"] == "fm_dit_latent"
    contrasts = aggregate.combination_contrasts()
    effects = [c for c in contrasts if c["kind"] == "effect"]
    assert sorted(c["name"] for c in effects) == ["B"] * 3 + ["C"] * 3 + ["D"] * 3
    assert {(c["name"], c["context"]) for c in contrasts if c["kind"] == "interaction"} == {
        ("B×C", "U-Net"), ("C×D", "ε"), ("B×D", "潛空間"),
    }
    residual = [c for c in contrasts if c["kind"] == "residual"]
    assert len(residual) == 1 and sum(weight**2 for _, weight in residual[0]["terms"]) == 8
    for contrast in contrasts:
        assert sum(weight for _, weight in contrast["terms"]) == pytest.approx(0.0)  # 都是對比
        assert sum(weight**2 for _, weight in contrast["terms"]) == {"effect": 2, "interaction": 4, "residual": 8}[contrast["kind"]]


def _write_combination_cells(directory) -> None:
    """合成的格位：TSTR = 0.60 + 目標 0.01 + 骨幹 −0.02 + 空間 −0.03，潛空間裡目標與骨幹一起換再多 +0.02；種子每個 +0.004。"""
    from genlab import registry

    for cell in _primary_cells():
        spec = registry.spec(cell.model)
        tstr = 0.60 + 0.004 * cell.train_seed
        if spec.family == "diffusion":
            velocity, dit, latent = spec.objective == "velocity", spec.backbone == "dit", spec.space == "latent"
            tstr += 0.01 * velocity - 0.02 * dit - 0.03 * latent + 0.02 * (velocity and dit and latent)
        _write_cell(directory, cell, tstr=tstr)


def test_the_combination_table_recovers_a_planted_interaction(primary_dir) -> None:  # noqa: F811
    aggregate = load_script("aggregate")
    _write_combination_cells(primary_dir)
    cells = aggregate.load_cells()
    summary = aggregate.combination_summary(cells, 2.0)
    tstr = summary["metrics"]["TSTR (pp)"]
    assert len(summary["corners"]) == 7 and tstr["pooled_dof"] == 14 and tstr["pooled_std"] == pytest.approx(0.4)
    assert tstr["wide"] == []
    by = {(c["kind"], c["name"], c["context"]): c for c in tstr["contrasts"]}
    assert by[("effect", "B", "U-Net、像素")]["value"] == pytest.approx(1.0)
    assert by[("effect", "B", "U-Net、潛空間")]["value"] == pytest.approx(1.0)
    assert by[("effect", "B", "DiT、潛空間")]["value"] == pytest.approx(3.0)
    assert by[("effect", "D", "ε、像素")]["value"] == pytest.approx(-2.0)
    assert by[("effect", "C", "ε、U-Net")]["value"] == pytest.approx(-3.0)
    assert by[("interaction", "B×C", "U-Net")]["value"] == pytest.approx(0.0, abs=1e-9)
    assert by[("interaction", "C×D", "ε")]["value"] == pytest.approx(0.0, abs=1e-9)
    assert by[("interaction", "B×D", "潛空間")]["value"] == pytest.approx(2.0)
    assert by[("residual", "三者合一 − 三個單一效果之和", "")]["value"] == pytest.approx(2.0)
    mrd = aggregate.minimum_resolvable_difference(0.4, 3, 14)
    assert by[("effect", "B", "U-Net、像素")]["threshold"] == pytest.approx(mrd)
    assert by[("interaction", "B×D", "潛空間")]["threshold"] == pytest.approx(math.sqrt(2) * mrd)
    assert by[("residual", "三者合一 − 三個單一效果之和", "")]["threshold"] == pytest.approx(2 * mrd)
    assert by[("interaction", "B×D", "潛空間")]["resolved"] is True and by[("interaction", "B×C", "U-Net")]["resolved"] is False

    md_path, csv_path = aggregate.write_combination_tables(cells)
    text = md_path.read_text(encoding="utf-8")
    assert text.count("## w = ") == 6 and "（主要的對比在這個 w 上）" in text and "MNIST" not in text
    assert "| 交互作用 B×D | 潛空間 | +2.00 |" in text and "三階交互作用無法估計" in text
    assert "`fm_dit_latent`" in text and "DiT 對 U-Net 的前向計算量比：像素 1.00、潛空間 1.00" in text
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {r["kind"] for r in rows} == {"corner", "effect", "interaction", "residual"}
    assert len([r for r in rows if r["kind"] == "corner" and r["metric"] == "TSTR (pp)"]) == 7 * 6

    record = aggregate.make_f13(cells)
    assert record["figure_id"] == "F13" and (primary_dir / "figures" / record["file"]).exists()
    assert aggregate.make_f13 in aggregate.F_SERIES and "MNIST" not in record["caption"]
    # F3 照定義替每個 w_main 的設定畫一點：新配方有自己的顏色，不是預設的灰
    assert all(name in aggregate.MODEL_STYLE for name in ("fm_unet_latent", "ddpm_dit_latent", "fm_dit_latent"))
    assert aggregate.make_f3(cells) is not None


def test_the_combination_outputs_and_axis_groups_exist_only_in_the_primary_directory(primary_dir, tmp_path_factory, monkeypatch) -> None:  # noqa: F811
    aggregate = load_script("aggregate")
    groups = aggregate.axis_groups()
    assert [axis for axis, _ in groups][-4:] == ["BC", "CD", "BCD", "shared"]
    assert [g for g in groups if g[0] not in ("BC", "CD", "BCD")] == aggregate.AXIS_GROUPS
    root = tmp_path_factory.mktemp("mnist_root")
    monkeypatch.chdir(root)
    assert aggregate.axis_groups() == aggregate.AXIS_GROUPS
    assert aggregate.write_combination_tables([]) == () and aggregate.make_f13([]) is None
