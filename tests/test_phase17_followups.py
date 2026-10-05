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
    assert MODEL_CALLS_PER_STEP == {"heun": 2}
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
        assert not any(c.sampler == "heun" for c in cells)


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
    """
    ddim = {20: 0.62, 40: 0.66, 100: 0.68, 200: 0.69}
    jitter = (-0.0005, 0.0, 0.0005)
    for cell in _primary_cells():
        seed_term = 0.004 * cell.train_seed
        tstr = 0.60 + 0.006 * cell.train_seed
        if cell.w == 2.0 and cell.nfe in ddim and (cell.model, cell.sampler) in (
            ("ddpm_unet_pixel", "ddim"), ("fm_unet_pixel", "euler"), ("fm_unet_pixel", "heun"),
        ):
            euler = ddim[cell.nfe] - (0.02 if cell.nfe == 20 else 0.0)
            if cell.sampler == "ddim":
                tstr = ddim[cell.nfe] + seed_term
            elif cell.sampler == "euler":
                tstr = euler + seed_term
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
    tstr = summary["metrics"]["TSTR (pp)"]
    assert summary["nfe"] == [20, 40, 100, 200] and summary["primary_nfe"] == 20 and summary["check_nfe"] == 200
    assert tstr["points"][20]["euler_minus_ddim"] == pytest.approx(-2.0)
    assert tstr["points"][20]["heun_minus_euler"] == pytest.approx(100 * heun_lift)
    assert len(tstr["points"][20]["paired"]) == 3
    # 配對差只在 NFE 20 有離散（±0.05 pp），四個點合併：√(2·0.05² / 8)，自由度 8
    assert tstr["paired_dof"] == 8 and tstr["paired_std"] == pytest.approx(math.sqrt(2 * 0.05**2 / 8))
    # 每一組的種子標準差都是 0.4 pp 上下，十二組合併，自由度 24
    assert tstr["pooled_dof"] == 24 and tstr["pooled_std"] == pytest.approx(0.4, abs=0.02)
    assert tstr["mrd"] == pytest.approx(aggregate.minimum_resolvable_difference(tstr["pooled_std"], 3, 24))
    assert summary["check_passed"] is True

    md_path, csv_path = aggregate.write_integrator_tables(cells)
    text = md_path.read_text(encoding="utf-8")
    main = text[text.index("## w = 2"):text.index("## w = 1")]
    assert f"**{expected}" in main and "檢核（NFE 200 上 Heun 與 Euler 應在 MRD 內）：通過" in main
    assert "## w = 1" in text and "主要的點是 NFE 10" in text
    assert "MNIST" not in text
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    heun20 = [r for r in rows if (r["w"], r["nfe"], r["metric"], r["sampler"]) == ("2.0", "20", "TSTR (pp)", "Heun")]
    assert len(heun20) == 1 and heun20[0]["n_seeds"] == "3"
    assert float(heun20[0]["heun_minus_euler"]) == pytest.approx(100 * heun_lift)
    assert {r["sampler"] for r in rows} == {"DDIM", "Euler", "Heun"}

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
