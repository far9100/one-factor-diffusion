# aggregate.py 在 Phase 6 定案時補上的兩件事（plan.md §5 Phase 6 任務 5、§4.10）：
# 對三個種子的聚合，以及 epoch 時間的警告。
"""三個種子到齊之後，圖上的每一點都必須是種子的平均，而不是「最後讀到的那一格」。

Phase 2 只有一個種子，F2 以 `{steps: cell}` 收集步數家族沒有問題；矩陣跑完後同一個步數
有三格，dict 會讓最後一個種子蓋掉前兩個，而祖先取樣的參考線又取第一格——同一張圖裡混著
兩個種子，而圖本身看不出來。這裡用差距很大的假格位直接驗證聚合函數的回傳值。

epoch 時間的警告（§4.10）沒有圖，只有一行輸出：一個慢很多的 epoch 通常是同時段有別的負載，
它會進 `train_seconds` 而且不會自己現形。
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest

from conftest import load_script
from genlab.matrix import make_cell_id
from genlab.utils import write_json

aggregate = load_script("aggregate")
ROOT = Path(__file__).resolve().parent.parent


def _cell(model: str, sampler: str, steps: int, w: float, seed: int, tstr: float, fd: float) -> dict:
    return {
        "model": model, "sampler": sampler, "steps": steps, "w": w, "train_seed": seed,
        "valid": True,
        "tstr": {"accuracy": tstr},
        "features": {"fd": fd},
        "efficiency": {"gflops_forward": 2.0, "nfe": steps * 2},
    }


def _step_family() -> list[dict]:
    cells = []
    for steps, base in [(10, 0.90), (50, 0.95)]:
        for seed in range(3):
            # 三個種子差得很開，「取到哪一格」與「取平均」一眼可分。
            cells.append(_cell("ddpm_unet_pixel", "ddim", steps, 2.0, seed,
                               base + 0.01 * seed, 10.0 * (seed + 1)))
    for seed in range(3):
        cells.append(_cell("ddpm_unet_pixel", "ancestral", 1000, 2.0, seed,
                           0.97 + 0.01 * seed, 5.0 * (seed + 1)))
    return cells


def test_family_curve_averages_the_seeds_per_step() -> None:
    curve = aggregate.family_curve(_step_family(), "ddpm_unet_pixel", "ddim", 2.0, "tstr.accuracy")
    assert [steps for steps, _, _ in curve] == [10, 50]
    assert curve[0][1] == pytest.approx(0.91)
    assert curve[1][1] == pytest.approx(0.96)
    assert curve[0][2] == pytest.approx(0.01)


def test_family_curve_ignores_other_w_and_has_no_std_for_one_seed() -> None:
    cells = _step_family() + [_cell("ddpm_unet_pixel", "ddim", 10, 8.0, 0, 0.5, 99.0)]
    curve = aggregate.family_curve(cells, "ddpm_unet_pixel", "ddim", 2.0, "features.fd")
    assert curve[0][1] == pytest.approx(20.0)
    # 一個種子時標準差是 None 而不是 0（與 mean_std 同一個約定）。
    assert aggregate.family_curve(cells, "ddpm_unet_pixel", "ddim", 8.0, "features.fd") == [
        (10, 99.0, None)
    ]


def test_ancestral_reference_is_the_seed_mean_not_the_first_cell() -> None:
    reference = aggregate.family_curve(
        _step_family(), "ddpm_unet_pixel", "ancestral", 2.0, "features.fd"
    )
    assert reference == [(1000, pytest.approx(10.0), pytest.approx(5.0))]


def test_configuration_points_gives_one_point_per_configuration() -> None:
    points = aggregate.configuration_points(_step_family(), 2.0)
    assert set(points) == {
        ("ddpm_unet_pixel", "ddim", 10),
        ("ddpm_unet_pixel", "ddim", 50),
        ("ddpm_unet_pixel", "ancestral", 1000),
    }
    assert all(len(group) == 3 for group in points.values())
    assert aggregate.configuration_points(_step_family(), 8.0) == {}


def test_main_table_csv_header_uses_section_4_8_identifiers(tmp_path, monkeypatch) -> None:
    """CSV 的欄名是識別字，不是顯示標題（§2.2 第 2 條、§4.8）。

    `.md` 可以寫「訓練秒數」，`.csv` 是給程式讀的：一個中文欄名或一個大寫的 `FD_mean`
    等於要下游自己再對一次名字。`all_cells.csv` 用的是 `fd`，主表不能是第二種拼法。
    """
    monkeypatch.setattr(aggregate, "TABLES_DIR", tmp_path)
    path = aggregate.write_main_table_csv([], 2.0)
    header = path.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert header[:8] == ["label", "model", "sampler", "steps", "w", "knob", "knob_value", "n_seeds"]
    assert all(name.isascii() and name == name.lower() for name in header), header
    assert {"fd_mean", "fd_std", "params", "gflops_per_image", "train_seconds"} <= set(header)


def test_slow_epoch_warning_fires_only_above_the_ratio(tmp_path, monkeypatch) -> None:
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    # 1.2 倍不警告、2.0 倍警告；只有一個 epoch 的紀錄沒有中位數可比，略過。
    write_json(train_dir / "flat_s0.json", {"model": "flat", "epoch_seconds": [10.0] * 9 + [12.0]})
    write_json(train_dir / "slow_s0.json", {"model": "slow", "epoch_seconds": [10.0] * 9 + [20.0]})
    write_json(train_dir / "short_s0.json", {"model": "short", "epoch_seconds": [10.0]})
    monkeypatch.setattr(aggregate, "TRAIN_RESULTS_DIR", train_dir)
    monkeypatch.setattr(aggregate, "ABLATION_TRAIN_DIR", tmp_path / "ablation_train")  # Phase 10 起兩個目錄都讀
    warnings = aggregate.slow_epoch_warnings()
    assert len(warnings) == 1
    assert "slow_s0.json" in warnings[0] and "2.00" in warnings[0]


def test_readme_blocks_are_rewritten_between_markers_only(tmp_path, monkeypatch) -> None:
    """README 的結果數字只能由 aggregate.py 從 results/ 產生（§2.2 第 10 條）。

    標記之間整段換掉，標記之外一個字都不動；沒有標記的檔案不碰。
    """
    monkeypatch.setattr(aggregate, "TRAIN_RESULTS_DIR", tmp_path / "train")
    monkeypatch.setattr(aggregate, "REFERENCE_DIR", tmp_path / "reference")
    readme = tmp_path / "README.md"
    readme.write_text(
        "前言\n<!-- aggregate:main-table -->\n舊表\n<!-- /aggregate:main-table -->\n中段\n"
        "<!-- aggregate:measured-time -->\n舊時間\n<!-- /aggregate:measured-time -->\n結尾\n",
        encoding="utf-8",
    )
    assert aggregate.write_readme_blocks([], 2.0, readme) == 2
    text = readme.read_text(encoding="utf-8")
    assert "舊表" not in text and "舊時間" not in text
    assert text.startswith("前言\n") and "\n中段\n" in text and text.rstrip().endswith("結尾")
    assert "| 設定 |" in text and "GPU-小時" in text
    plain = tmp_path / "plain.md"
    plain.write_text("沒有標記\n", encoding="utf-8")
    assert aggregate.write_readme_blocks([], 2.0, plain) == 0
    assert plain.read_text(encoding="utf-8") == "沒有標記\n"


def test_repo_readme_main_table_is_the_generated_one() -> None:
    """倉庫裡 README 的主表必須與 results/tables/main_table.md 逐字相同。

    數字改了而沒重跑 scripts/aggregate.py，這條就會紅——那正是 §2.2 第 10 條要擋的事。
    """
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    table = (ROOT / "results" / "tables" / "main_table.md").read_text(encoding="utf-8").splitlines()
    start = readme.index("<!-- aggregate:main-table -->") + len("<!-- aggregate:main-table -->")
    end = readme.index("<!-- /aggregate:main-table -->")
    block = readme[start:end].strip().splitlines()
    assert block == table[2:], "README 的主表區塊與 main_table.md 不一致，請重跑 scripts/aggregate.py"


# --------------------------------------------------------------------------------------
# Phase 8：旋鈕由 cell_id 反解、主表的 E／F 列、F6 只畫擴散模型
# --------------------------------------------------------------------------------------


def test_knob_of_reads_the_cell_id_and_falls_back_to_w() -> None:
    """108 份舊 JSON 沒有 `knob` 鍵、ψ = ∞ 的 `knob_value` 是 null：旋鈕一律由 `cell_id` 還原。"""
    assert aggregate.knob_of({"w": 2.0}) == ("w", 2.0)
    assert aggregate.knob_of({"cell_id": "ddpm_unet_pixel-ddim50-w2.0-s0", "w": 2.0}) == ("w", 2.0)
    assert aggregate.knob_of({"cell_id": "cvae_bern_pixel-prior1-tau0.85-s1", "w": None}) == ("tau", 0.85)
    psi = aggregate.knob_of({"cell_id": "cgan_sn_pixel-direct1-psiinf-s2", "w": None, "knob_value": None})
    assert psi == ("psi", math.inf)
    assert aggregate.knob_text("w", 2.0) == "w = 2"
    assert aggregate.knob_text("psi", math.inf) == "ψ = ∞"


def test_all_cells_csv_fills_the_knob_columns_from_the_cell_id(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(aggregate, "TABLES_DIR", tmp_path)
    old = {"cell_id": "ddpm_unet_pixel-ancestral1000-w2.0-s0", "model": "ddpm_unet_pixel",
           "axis": "baseline", "sampler": "ancestral", "steps": 1000, "w": 2.0, "train_seed": 0, "valid": True}
    new = {"cell_id": "cgan_sn_pixel-direct1-psiinf-s1", "model": "cgan_sn_pixel", "axis": "F",
           "sampler": "direct", "steps": 1, "w": None, "knob": "psi", "knob_value": None,
           "train_seed": 1, "valid": True}
    path = aggregate.write_all_cells_csv([old, new])
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    header = list(rows[0])
    # §4.8 的欄位順序：knob 與 knob_value 緊跟在 w 後面
    assert header[:10] == ["cell_id", "model", "axis", "sampler", "steps", "w", "knob", "knob_value",
                           "train_seed", "valid"]
    assert (rows[0]["w"], rows[0]["knob"], rows[0]["knob_value"]) == ("2.0", "w", "2.0")
    assert (rows[1]["w"], rows[1]["knob"], rows[1]["knob_value"]) == ("", "psi", "inf")


def _phase8_cell(model: str, sampler: str, value: float, seed: int, tstr: float) -> dict:
    return {
        "cell_id": make_cell_id(model, sampler, 1, value, seed),
        "model": model, "sampler": sampler, "steps": 1, "w": None, "train_seed": seed, "valid": True,
        "tstr": {"accuracy": tstr},
        "features": {"fd": 1.0},
        "efficiency": {"gflops_forward": 0.1, "nfe": 1, "params": 5},
    }


def test_main_table_selects_e_and_f_at_their_main_knob_values(tmp_path, monkeypatch) -> None:
    """主表多了 E 與 F 兩列：各在自己旋鈕的主值上（τ = 1、ψ = ∞），銳利化的格位不進表。"""
    cells = _step_family()
    cells += [_phase8_cell("cvae_bern_pixel", "prior", 1.0, s, 0.90 + 0.01 * s) for s in range(3)]
    cells += [_phase8_cell("cvae_bern_pixel", "prior", 0.7, s, 0.5) for s in range(3)]
    cells += [_phase8_cell("cgan_sn_pixel", "direct", math.inf, 0, 0.8)]
    cells += [_phase8_cell("cgan_sn_pixel", "direct", 1.0, 0, 0.1)]

    rows = {row["label"]: row for row in aggregate.main_table_rows(cells, 2.0)}
    assert list(rows) == [label for label, *_ in aggregate.MAIN_TABLE_ROWS]
    assert rows["baseline"]["n"] == 3 and rows["baseline"]["knob"] == "w"
    assert rows["E: VAE"]["n"] == 3 and rows["E: VAE"]["knob_value"] == 1.0
    assert rows["E: VAE"]["metrics"]["TSTR"][0] == pytest.approx(0.91)
    assert rows["F: GAN"]["n"] == 1 and rows["F: GAN"]["knob_value"] == math.inf
    assert rows["F: GAN"]["metrics"]["TSTR"] == (0.8, None)
    # GFLOPs/張 = 單次前向 × NFE；一次前向就是單次前向
    assert rows["E: VAE"]["single"]["GFLOPs/張"] == pytest.approx(0.1)

    body = "\n".join(aggregate.main_table_body(cells, 2.0))
    assert "| E: VAE (n=3) | τ = 1 |" in body
    assert "| F: GAN (n=1) | ψ = ∞ |" in body

    monkeypatch.setattr(aggregate, "TABLES_DIR", tmp_path)
    csv_path = aggregate.write_main_table_csv(aggregate.main_table_rows(cells, 2.0), 2.0)
    with csv_path.open(encoding="utf-8", newline="") as handle:
        table = {row["label"]: row for row in csv.DictReader(handle)}
    assert (table["baseline"]["w"], table["baseline"]["knob"], table["baseline"]["knob_value"]) == ("2.0", "w", "2.0")
    assert (table["F: GAN"]["w"], table["F: GAN"]["knob"], table["F: GAN"]["knob_value"]) == ("", "psi", "inf")


def test_f6_ignores_training_summaries_of_non_diffusion_models(tmp_path, monkeypatch) -> None:
    """F6 只畫四個擴散網路（§4.10）：一份 VAE 的訓練摘要不能讓它多一格或查地板時崩掉。"""
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    write_json(train_dir / "cvae_bern_pixel_s0.json", {
        "model": "cvae_bern_pixel", "train_seed": 0, "loss_curve": [100.0, 90.0],
        "loss_curve_stride": 100, "last_epoch_mean_loss": 90.0,
    })
    monkeypatch.setattr(aggregate, "TRAIN_RESULTS_DIR", train_dir)
    monkeypatch.setattr(aggregate, "REFERENCE_DIR", tmp_path / "reference")
    monkeypatch.setattr(aggregate, "FIGURES_DIR", tmp_path / "figures")
    record = aggregate.make_f6([])
    assert record is not None and (tmp_path / "figures" / record["file"]).exists()
    assert "cvae" not in record["caption"]


def test_f6_does_not_blame_constant_coordinates_when_there_are_none(tmp_path, monkeypatch) -> None:
    """F6 的圖說（§4.10）：常數座標的比例是 0（CIFAR-10）時，不能說像素地板低是因為常數座標，要改引逐座標的變異數；
    比例大於 0（MNIST）時維持原來那一句。"""
    train_dir, reference_dir = tmp_path / "train", tmp_path / "reference"
    train_dir.mkdir()
    reference_dir.mkdir()
    write_json(train_dir / "ddpm_unet_pixel_s0.json", {
        "model": "ddpm_unet_pixel", "train_seed": 0, "loss_curve": [0.2, 0.05],
        "loss_curve_stride": 100, "last_epoch_mean_loss": 0.05,
    })
    monkeypatch.setattr(aggregate, "TRAIN_RESULTS_DIR", train_dir)
    monkeypatch.setattr(aggregate, "REFERENCE_DIR", reference_dir)
    monkeypatch.setattr(aggregate, "FIGURES_DIR", tmp_path / "figures")

    def floors(constant: float, latent: float) -> dict:
        return {
            "mean_alpha_bar": 0.2755,
            "eps_pixel": {"floor": 0.17, "per_coordinate_variance_mean": 0.248, "constant_fraction": constant},
            "eps_latent": {"floor": latent}, "velocity_pixel": {"floor": 0.6},
        }

    write_json(reference_dir / "loss_floors.json", floors(0.0, 0.24))
    caption = aggregate.make_f6([])["caption"]
    assert "是常數" not in caption and "變異數平均是 0.2480" in caption and "潛空間的地板反而更高" in caption

    # 潛空間的地板沒有比較高時，不說它「反而更高」
    write_json(reference_dir / "loss_floors.json", floors(0.0, 0.10), overwrite=True)
    caption = aggregate.make_f6([])["caption"]
    assert "變異數平均是 0.2480" in caption and "反而更高" not in caption

    write_json(reference_dir / "loss_floors.json", floors(0.171, 0.24), overwrite=True)
    caption = aggregate.make_f6([])["caption"]
    assert "17.1% 的座標在訓練集上是常數" in caption and "變異數平均" not in caption


def test_coverage_recall_note_defines_recall_on_real_samples() -> None:
    """recall 是真實樣本落進生成樣本球內的比例（`feature_metrics.prdc`）；「生成樣本落在真實流形上」是 precision 的定義。"""
    rows = [
        {"label": "a", "metrics": {"coverage": (0.9, None), "recall": (0.6, None)}},
        {"label": "b", "metrics": {"coverage": (0.8, None), "recall": (0.7, None)}},
    ]
    note = aggregate.coverage_recall_note(rows)
    assert "排序不一致" in note
    assert "recall 問真實樣本落不落進生成樣本的鄰域" in note and "recall 問生成樣本" not in note


def test_main_table_formats_one_shot_scale_numbers_with_significant_digits() -> None:
    """一次前向的模型每張 0.03 GFLOPs、整個集合 0.2 秒：擴散尺度的 `{:.1f}`／`{:.0f}` 會印成 0.0 與 0，
    所以這兩欄低於 10 時用有效位數；擴散的列（數百以上）一個字都不變。"""
    cell = _phase8_cell("cvae_bern_pixel", "prior", 1.0, 0, 0.9)
    cell["efficiency"] = {"gflops_forward": 0.0294, "nfe": 1, "params": 1784357, "train_seconds": 84.0, "gen_seconds": 0.16}
    body = "\n".join(aggregate.main_table_body([cell], 2.0))
    e_row = next(line for line in body.splitlines() if line.startswith("| E: VAE"))
    assert "| 1,784,357 | 0.0294 | 1 | 84 | 0.16 |" in e_row
    diffusion = _cell("ddpm_unet_pixel", "ancestral", 1000, 2.0, 0, 0.97, 28.0)
    diffusion["efficiency"] = {"gflops_forward": 2.8236, "nfe": 2000, "params": 12517761, "train_seconds": 1683.4, "gen_seconds": 4884.2}
    body = "\n".join(aggregate.main_table_body([diffusion], 2.0))
    base_row = next(line for line in body.splitlines() if line.startswith("| baseline"))
    assert "| 12,517,761 | 5647.2 | 2000 | 1683 | 4884 |" in base_row


# --------------------------------------------------------------------------------------
# Phase 8：等效 w、消融表、似然表、F9／F10（plan.md §4.10）
# --------------------------------------------------------------------------------------


def _coverage_cell(model: str, sampler: str, steps: int, knob: str, value: float, seed: int, coverage: float,
                   tstr: float | None = 0.9, density: float = 1.0) -> dict:
    cell = {
        "cell_id": make_cell_id(model, sampler, steps, value, seed),
        "model": model, "sampler": sampler, "steps": steps, "w": value if knob == "w" else None,
        "train_seed": seed, "valid": True,
        "features": {"fd": 10.0, "prdc": {"coverage": coverage, "density": density}},
        "efficiency": {"gflops_forward": 1.0, "nfe": 1},
    }
    if tstr is not None:
        cell["tstr"] = {"accuracy": tstr}
    return cell


def test_inverse_piecewise_linear_interpolates_and_reports_out_of_range() -> None:
    curve = [(1.0, 0.92), (1.5, 0.90), (2.0, 0.88), (3.0, 0.80)]
    assert aggregate.inverse_piecewise_linear(curve, 0.89) == pytest.approx(1.75)
    assert aggregate.inverse_piecewise_linear(curve, 0.84) == pytest.approx(2.5)
    assert aggregate.inverse_piecewise_linear(curve, 0.92) == pytest.approx(1.0)
    assert aggregate.inverse_piecewise_linear(curve, 0.95) is None
    assert aggregate.inverse_piecewise_linear(curve, 0.70) is None
    # 平的線段：回線段起點
    assert aggregate.inverse_piecewise_linear([(1.0, 0.9), (2.0, 0.9)], 0.9) == 1.0


def test_equivalent_w_rows_use_seed_mean_coverage_against_the_baseline_curve() -> None:
    cells = []
    for w, cov in ((1.0, 0.92), (2.0, 0.88), (3.0, 0.80)):
        for seed in range(3):
            cells.append(_coverage_cell("ddpm_unet_pixel", "ancestral", 1000, "w", w, seed, cov))
    for tau, cov in ((0.7, 0.86), (1.0, 0.90), (1.2, 0.95)):
        for seed in range(3):
            cells.append(_coverage_cell("cvae_bern_pixel", "prior", 1, "tau", tau, seed, cov + 0.01 * (seed - 1)))
    cells.append(_coverage_cell("cgan_sn_pixel", "direct", 1, "psi", math.inf, 0, 0.84))
    rows = {(r["family"], r["value"]): r for r in aggregate.equivalent_w_rows(cells)}
    assert set(rows) == {("E", 0.7), ("E", 1.0), ("E", 1.2), ("F", math.inf)}
    assert rows[("E", 0.7)]["coverage_mean"] == pytest.approx(0.86) and rows[("E", 0.7)]["n_seeds"] == 3
    assert rows[("E", 0.7)]["equivalent_w"] == pytest.approx(2.25)
    assert rows[("E", 1.0)]["equivalent_w"] == pytest.approx(1.5)
    assert rows[("E", 1.2)]["equivalent_w"] is None  # 高於基準的最高 coverage
    assert rows[("F", math.inf)]["equivalent_w"] == pytest.approx(2.5) and rows[("F", math.inf)]["n_seeds"] == 1


def test_equivalent_w_rows_report_the_tstr_gap_at_matched_coverage() -> None:
    """同一個 coverage 下的 TSTR 差：基準 TSTR 在等效 w 上線性內插，差的標準誤合併家族與基準的種子標準誤。"""
    cells = []
    for w, cov, tstr in ((1.0, 0.92, 0.980), (2.0, 0.88, 0.970), (3.0, 0.80, 0.960)):
        for seed in range(3):
            cells.append(_coverage_cell("ddpm_unet_pixel", "ancestral", 1000, "w", w, seed, cov, tstr=tstr + 0.001 * (seed - 1)))
    for seed in range(3):
        cells.append(_coverage_cell("cgan_sn_pixel", "direct", 1, "psi", math.inf, seed, 0.90, tstr=0.979 + 0.001 * (seed - 1)))
    row = next(r for r in aggregate.equivalent_w_rows(cells) if r["family"] == "F")
    assert row["equivalent_w"] == pytest.approx(1.5)
    assert row["baseline_tstr"] == pytest.approx(0.975)
    assert row["tstr_mean"] == pytest.approx(0.979)
    assert row["tstr_gap"] == pytest.approx(0.004)
    assert row["tstr_gap_se"] == pytest.approx(math.sqrt(2) * 0.001 / math.sqrt(3))
    assert aggregate.interpolate_at_w(aggregate.baseline_tstr_points(cells), 5.0) == (None, None)


def test_ablation_group_covers_every_variant() -> None:
    from genlab.matrix import VARIANTS, build_ablation_matrix

    for name in VARIANTS:
        assert aggregate.ablation_group(name) in aggregate.ABLATION_GROUP_ORDER, name
    assert aggregate.ablation_group("cvae_cb_pixel") == "E-lik"
    assert aggregate.ablation_group("cvae_bern_pixel") == "E-gate"
    assert aggregate.ablation_group("cgan_sn_pixel_noema") == "F-ema"
    assert aggregate.ablation_group("cgan_mlp2014_pixel_adam") == "F-r1"
    assert {aggregate.ablation_group(c.model) for c in build_ablation_matrix()} == set(aggregate.ABLATION_GROUP_ORDER)


def test_ablation_records_separate_matrix_cells_from_kept_records(tmp_path, monkeypatch) -> None:
    """歸檔的舊主設定格位與舊變體名的格位都列出並標「歸檔」；ablation/cells/ 裡的矩陣外 JSON 也列出；只有矩陣內的進表。"""
    monkeypatch.setattr(aggregate, "ABLATION_CELLS_DIR", tmp_path / "cells")
    monkeypatch.setattr(aggregate, "ARCHIVE_CELLS_DIR", tmp_path / "archive")
    in_matrix_id = "cvae_cb_pixel-prior1-tau1.0-s0"
    stray_id = "cvae_cb_pixel-prior1-tau0.5-s1"
    outside_id = "cvae_cb_pixel-prior1-tau0.5-s2"
    legacy_id = "cvae_cb_pixel_bern-prior1-tau1.0-s0"
    for directory, ids in (("cells", (in_matrix_id, stray_id)), ("archive", (outside_id, legacy_id))):
        (tmp_path / directory).mkdir()
        for cid in ids:
            write_json(tmp_path / directory / f"{cid}.json",
                       {"cell_id": cid, "valid": True, "tstr": {"accuracy": 0.5}, "features": {"fd": 1.0, "prdc": {}}})
    records, extra = aggregate.ablation_records()
    assert set(records) == {in_matrix_id}
    assert {e["cell_id"]: e["reason"] for e in extra} == {
        stray_id: "不在消融矩陣內（λ 成像）",
        outside_id: "歸檔：不在消融矩陣內（λ 成像）",
        legacy_id: "歸檔：舊模型名",
    }


def test_ablation_tables_list_every_matrix_cell_with_base_reference_rows(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(aggregate, "ABLATION_CELLS_DIR", tmp_path / "ablation")
    monkeypatch.setattr(aggregate, "ABLATION_TRAIN_DIR", tmp_path / "ablation_train")
    monkeypatch.setattr(aggregate, "TRAIN_RESULTS_DIR", tmp_path / "train")
    monkeypatch.setattr(aggregate, "VAE_LIKELIHOOD_DIR", tmp_path / "likelihood")
    monkeypatch.setattr(aggregate, "TABLES_DIR", tmp_path / "tables")
    monkeypatch.setattr(aggregate, "SUPERSEDED_LAMBDA_DIR", tmp_path / "superseded")
    monkeypatch.setattr(aggregate, "ARCHIVE_CELLS_DIR", tmp_path / "archive")
    (tmp_path / "ablation").mkdir()
    done = _coverage_cell("cvae_bern_pixel_dz2", "prior", 1, "tau", 1.0, 0, 0.5)
    write_json(tmp_path / "ablation" / f"{done['cell_id']}.json", done)
    main_cells = [_coverage_cell("cvae_bern_pixel", "prior", 1, "tau", 1.0, 0, 0.9)]
    md_path, csv_path = aggregate.write_ablation_tables(main_cells)
    text = md_path.read_text(encoding="utf-8")
    assert "矩陣 72 格，已評估 1 格" in text
    assert "| E-dz | `cvae_bern_pixel_dz2` | `cvae_bern_pixel` | d_z=2 | prior | tau | 1.0 | 0 | True | 0.9000 |" in text
    assert "| E-dz（基底） | `cvae_bern_pixel` |" in text  # 基底同 (prior, 1.0, 0) 的主矩陣格位
    assert "E-lik：似然與資料表示法" in text
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert sum(r["is_reference"] == "0" for r in rows) == 72
    assert any(r["is_reference"] == "1" and r["model"] == "cvae_bern_pixel" for r in rows)
    assert {r["group"] for r in rows} == set(aggregate.ABLATION_GROUP_ORDER)


def test_ablation_table_shows_the_lambda_rendering_next_to_the_decoder_mean(tmp_path, monkeypatch) -> None:
    """CB 列的 λ 成像紀錄（superseded_lambda/）與矩陣裡同一格的均值成像並列；沒有舊紀錄時整節不出現。"""
    for name in ("ABLATION_CELLS_DIR", "ABLATION_TRAIN_DIR", "TRAIN_RESULTS_DIR", "VAE_LIKELIHOOD_DIR", "TABLES_DIR", "ARCHIVE_CELLS_DIR"):
        monkeypatch.setattr(aggregate, name, tmp_path / name.lower())
    monkeypatch.setattr(aggregate, "SUPERSEDED_LAMBDA_DIR", tmp_path / "superseded")
    md_path, _ = aggregate.write_ablation_tables([])
    assert "CB 列的成像" not in md_path.read_text(encoding="utf-8")

    cid = "cvae_bern_pixel_cbwarp-gmm1-tau1.0-s0"

    def record(fd: float, coverage: float) -> dict:
        return {"cell_id": cid, "valid": True, "tstr": {"accuracy": 0.97}, "trts": {"accuracy": 0.98},
                "features": {"fd": fd, "prdc": {"density": 0.5, "coverage": coverage}}}

    (tmp_path / "superseded").mkdir()
    (tmp_path / "ablation_cells_dir").mkdir()
    write_json(tmp_path / "superseded" / f"{cid}.json", record(43.87, 0.69))
    write_json(tmp_path / "ablation_cells_dir" / f"{cid}.json", record(18.02, 0.914))
    text = aggregate.write_ablation_tables([])[0].read_text(encoding="utf-8")
    assert "### CB 列的成像：λ（論文慣例）→ 解碼器均值 μ(λ)" in text
    assert "| `cvae_bern_pixel_cbwarp` | gmm |" in text
    assert "43.87 → 18.02" in text and "0.690 → 0.914" in text
    assert "那 1 份紀錄" in text

    # 同 id 的均值成像格位還沒有紀錄時照樣列出，箭頭右邊是「—」
    waiting = "cvae_cb_pixel-prior1-tau1.0-s1"
    write_json(tmp_path / "superseded" / f"{waiting}.json", {**record(40.0, 0.7), "cell_id": waiting})
    text = aggregate.write_ablation_tables([])[0].read_text(encoding="utf-8")
    assert "| `cvae_cb_pixel` | prior | 1 | 0.9700 → — |" in text
    assert "那 2 份紀錄" in text
    assert aggregate.is_continuous_bernoulli("cvae_cb_pixel") and not aggregate.is_continuous_bernoulli("cvae_bern_pixel_sigma")


def test_e_lik_rows_average_the_seeds_that_have_records(tmp_path, monkeypatch) -> None:
    """E-lik 表每格是有紀錄的種子的 mean ± std；「種子」欄是 prior 格位數；沒有紀錄的列照樣出現。"""
    monkeypatch.setattr(aggregate, "ABLATION_TRAIN_DIR", tmp_path / "train")
    monkeypatch.setattr(aggregate, "TRAIN_RESULTS_DIR", tmp_path / "main_train")
    monkeypatch.setattr(aggregate, "VAE_LIKELIHOOD_DIR", tmp_path / "likelihood")
    (tmp_path / "train").mkdir()
    (tmp_path / "likelihood").mkdir()
    name = "cvae_bern_pixel_cbwarp001"
    ablation: dict[str, dict] = {}
    for seed, (elbo, fd, degenerate) in enumerate(((100.0, 20.0, False), (110.0, 30.0, True))):
        write_json(tmp_path / "train" / f"{name}_s{seed}.json",
                   {"likelihood": "cb", "data": "warp", "logits_p99": 10.0 + seed, "degenerate_likelihood": degenerate})
        write_json(tmp_path / "likelihood" / f"{name}_s{seed}_k100.json", {"elbo_true_label": elbo})
        for sampler in ("prior", "gmm"):
            cid = f"{name}-{sampler}1-tau1.0-s{seed}"
            ablation[cid] = {"cell_id": cid, "tstr": {"accuracy": 0.9}, "features": {"fd": fd, "prdc": {"coverage": 0.8}}}
    rows = {row[0]: row for row in aggregate.e_lik_rows([], ablation)}
    row = rows[f"`{name}`"]
    assert row[1] == "cb／warp" and row[2] == "2"
    assert row[3] == "105.00 ± 7.07"
    assert row[4] == "—"
    assert row[7] == "10.5 ± 0.7"
    assert row[9] == "是（1／2）"
    assert row[10] == "0.9000 ± 0.0000" and row[11] == "25.00 ± 7.07"
    assert rows["`cvae_bern_pixel`（主設定）"][2] == "0" and rows["`cvae_bern_pixel`（主設定）"][3] == "—"
    assert len(rows) == 1 + 5


def test_vae_likelihood_table_handles_old_and_new_records(tmp_path, monkeypatch) -> None:
    """概似表同時讀現行紀錄與歸檔紀錄：舊紀錄缺的欄位印成「—」，歸檔的列帶「歸檔」標記，資料形式由 `data` 或 `binarised` 推出。"""
    monkeypatch.setattr(aggregate, "VAE_LIKELIHOOD_DIR", tmp_path / "likelihood")
    monkeypatch.setattr(aggregate, "ARCHIVE_LIKELIHOOD_DIR", tmp_path / "archive")
    monkeypatch.setattr(aggregate, "TABLES_DIR", tmp_path / "tables")
    (tmp_path / "likelihood").mkdir()
    (tmp_path / "archive").mkdir()
    write_json(tmp_path / "archive" / "cvae_cb_pixel_bern_s0.json", {
        "model": "cvae_cb_pixel_bern", "train_seed": 0, "k": 1000, "data": "binarise", "likelihood": "bernoulli",
        "elbo_true_label": -84.48, "iwae_true_label": -79.93, "iwae_class_marginal": -82.16, "nll_class_marginal": 82.16, "seconds": 582,
    })
    write_json(tmp_path / "likelihood" / "cvae_cb_pixel_s0.json", {
        "model": "cvae_cb_pixel", "train_seed": 0, "k": 1000, "binarised": False, "likelihood": "cb",
        "elbo_true_label": 6146.6, "iwae_true_label": 6233.2, "iwae_class_marginal": 6259.1, "nll_class_marginal": -6259.1, "seconds": 596,
    })
    write_json(tmp_path / "likelihood" / "cvae_bern_pixel_s0.json", {
        "model": "cvae_bern_pixel", "train_seed": 0, "k": 1000, "data": "binarise", "likelihood": "bernoulli",
        "elbo_true_label": -84.5, "reconstruction_true_label": -60.0, "kl_true_label": 24.5, "iwae_true_label": -80.0,
        "iwae_class_marginal": -82.2, "nll_class_marginal": 82.2, "aggregate_posterior_kl": {"mean": 3.1, "pooled": 2.0}, "seconds": 580,
    })
    rows = aggregate.likelihood_rows()
    assert [(r["model"], r["data"], r["archived"]) for r in rows] == [
        ("cvae_bern_pixel", "binarise", False), ("cvae_cb_pixel", "grey", False), ("cvae_cb_pixel_bern", "binarise", True),
    ]
    text = aggregate.write_vae_likelihood_table(rows).read_text(encoding="utf-8")
    assert "| `cvae_bern_pixel` | 0 | binarise | bernoulli | 1000 | -84.50 | -60.00 | 24.50 | -80.00 | -82.20 | 82.20 | 3.10 / 2.00 | 580 |" in text
    assert "| `cvae_cb_pixel` | 0 | grey | cb | 1000 | 6146.60 | — | — | 6233.20 | 6259.10 | -6259.10 | — / — | 596 |" in text
    assert "| `cvae_cb_pixel_bern`（歸檔） | 0 | binarise | bernoulli | 1000 | -84.48 | — | — | -79.93 | -82.16 | 82.16 | — / — | 582 |" in text
    assert "標「歸檔」的列來自" in text


def test_md_to_html_fragment_renders_tables_code_and_bold() -> None:
    html_lines = aggregate.md_to_html_fragment("# 標題\n\n一段 **粗** 與 `code` <b>。\n\n| a | b |\n|---|---|\n| `x` | **y** |\n")
    joined = "\n".join(html_lines)
    assert "<h3>標題</h3>" in joined
    assert "<p>一段 <strong>粗</strong> 與 <code>code</code> &lt;b&gt;。</p>" in joined
    assert "<table><tr><th>a</th><th>b</th></tr><tr><td><code>x</code></td><td><strong>y</strong></td></tr></table>" in joined


def test_f9_and_f10_draw_every_family_and_skip_unconditional_cells(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(aggregate, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(aggregate, "REFERENCE_DIR", tmp_path / "reference")
    cells = []
    for w, cov in ((1.0, 0.92), (2.0, 0.88)):
        for seed in range(3):
            cells.append(_coverage_cell("ddpm_unet_pixel", "ancestral", 1000, "w", w, seed, cov, tstr=0.97))
    cells += [_coverage_cell("cvae_bern_pixel", "prior", 1, "tau", tau, 0, cov, tstr=0.95) for tau, cov in ((0.7, 0.8), (1.0, 0.9))]
    cells.append(_coverage_cell("ae_prior_latent", "prior", 1, "tau", 1.0, 0, 0.02, tstr=None))  # 無條件：沒有 TSTR
    cells.append(_coverage_cell("ae_prior_latent", "gauss", 1, "tau", 1.0, 0, 0.59, tstr=0.9566))
    f9 = aggregate.make_f9(cells)
    f10 = aggregate.make_f10(cells)
    assert f9 is not None and f10 is not None
    assert (tmp_path / "figures" / f9["file"]).exists() and (tmp_path / "figures" / f10["file"]).exists()
    assert f9["series"] == ["baseline", "E: VAE prior", "C-link gauss"]
    assert f10["series"] == f9["series"]  # 兩張圖同一組序列（無條件的 prior 一律略）
    assert f9["figure_id"] == "F9" and f10["figure_id"] == "F10" and "F9" in f9["caption"]
    # 銳利化的方向：τ 與 ψ 都是往下（§4.2）；圖說曾寫成「τ 往上」。
    assert "τ 與 ψ 往下" in f10["caption"] and "τ 往上" not in f10["caption"]


def test_per_class_prdc_table_uses_seed_means_at_the_main_knob_value() -> None:
    """§4.10 的檢視頁要有逐類 PRDC 表：主表各列在主旋鈕值上，每類一欄，種子平均；沒有格位的列全是 `—`。"""
    def cell(model, sampler, steps, knob, value, seed, cov0):  # noqa: ANN001, ANN202
        c = _coverage_cell(model, sampler, steps, knob, value, seed, 0.9)
        c["features"]["prdc"]["per_class"] = {
            "coverage": [cov0 + 0.01 * k for k in range(10)],
            "density": [1.0 + 0.1 * seed] * 10,
        }
        return c

    cells = [cell("ddpm_unet_pixel", "ancestral", 1000, "w", 2.0, seed, 0.80 + 0.02 * seed) for seed in range(3)]
    cells.append(cell("ddpm_unet_pixel", "ancestral", 1000, "w", 1.0, 0, 0.5))  # 不是主值，不進表
    cells.append(cell("cvae_bern_pixel", "prior", 1, "tau", 1.0, 0, 0.6))
    rows = {r[0]: r[1:] for r in aggregate.per_class_prdc_rows(cells, "coverage", 2.0)}
    assert rows["baseline (n=3)"][0] == "0.820" and rows["baseline (n=3)"][9] == "0.910"
    assert rows["E: VAE (n=1)"][0] == "0.600"
    assert rows["F: GAN"] == ["—"] * 10 and rows["A: ddim50"] == ["—"] * 10
    density = {r[0]: r[1:] for r in aggregate.per_class_prdc_rows(cells, "density", 2.0)}
    assert density["baseline (n=3)"] == ["1.100"] * 10
    html = "\n".join(aggregate.per_class_prdc_section(cells, 2.0))
    assert "<h2>逐類的 PRDC" in html and html.count("<table>") == 2 and "<td>0.820</td>" in html


def test_measured_time_counts_only_cells_whose_evaluation_time_was_recorded(tmp_path, monkeypatch) -> None:
    """108 格舊 JSON 的 end_timestamp 蓋在評估之前（`-74` 之前），Phase 8 的格位都記到了：
    只加總記到的格位，並寫明沒記到的格數，不能整批說沒有。"""
    monkeypatch.setattr(aggregate, "TRAIN_RESULTS_DIR", tmp_path / "train")
    monkeypatch.setattr(aggregate, "REFERENCE_DIR", tmp_path / "reference")
    recorded = {
        "valid": True, "generation": {"generation_seconds": 10.0},
        "metadata": {"start_timestamp": "2026-09-14T00:00:00+00:00", "end_timestamp": "2026-09-14T00:01:00+00:00"},
    }
    stale = {
        "valid": True, "generation": {"generation_seconds": 100.0},
        "metadata": {"start_timestamp": "2026-09-14T00:00:00+00:00", "end_timestamp": "2026-09-14T00:00:00+00:00"},
    }
    lines = "\n".join(aggregate.measured_time_lines([recorded, stale]))
    assert "矩陣 1 格的評估：0.01 GPU-小時" in lines
    assert "其餘 1 格的 JSON 在 CHANGELOG `-74` 修正前寫出" in lines
    only_stale = "\n".join(aggregate.measured_time_lines([stale]))
    assert "不在此計算" in only_stale


def test_unsharpened_table_puts_every_family_at_the_identity_value_of_its_knob(tmp_path, monkeypatch) -> None:
    """未銳利化操作點表（§4.10）：擴散取 w = 1 而不是 w_main，E 取 τ = 1，F／F0 取 ψ = ∞，C-link 三個取樣器都有列；
    讀法那一行的方向詞由數字算出，「更忠實、更不多樣」只在 TRTS 全升且 coverage 全降時才是肯定句。"""
    cells = []
    for seed in range(3):
        low = _cell("ddpm_unet_pixel", "ancestral", 1000, 1.0, seed, 0.90, 5.0)
        low["trts"], low["features"]["prdc"] = {"accuracy": 0.95}, {"coverage": 0.95, "density": 0.9}
        high = _cell("ddpm_unet_pixel", "ancestral", 1000, 2.0, seed, 0.97, 3.0)
        high["trts"], high["features"]["prdc"] = {"accuracy": 0.99}, {"coverage": 0.90, "density": 1.0}
        cells += [low, high]
    cells += [_phase8_cell("cvae_bern_pixel", "prior", 1.0, 0, 0.93), _phase8_cell("cvae_bern_pixel", "prior", 0.7, 0, 0.5)]
    cells += [_phase8_cell("cgan_sn_pixel", "direct", math.inf, 0, 0.98), _phase8_cell("cgan_sn_pixel", "direct", 1.0, 0, 0.96)]
    cells += [_phase8_cell("cgan_mlp2014_pixel", "direct", math.inf, 0, 0.66)]
    cells += [_phase8_cell("ae_prior_latent", "gauss", 1.0, 0, 0.95)]

    rows = {row["label"]: row for row in aggregate.unsharpened_rows(cells)}
    assert list(rows) == [label for label, *_ in aggregate.UNSHARPENED_ROWS]
    assert rows["baseline"]["n"] == 3 and rows["baseline"]["knob_value"] == 1.0
    assert rows["baseline"]["metrics"]["TSTR"][0] == pytest.approx(0.90), "要 w = 1 的格位，不是 w_main 的 0.97"
    assert rows["E: VAE"]["metrics"]["TSTR"] == (0.93, None)
    assert rows["F: GAN"]["knob_value"] == math.inf and rows["F: GAN"]["metrics"]["TSTR"] == (0.98, None)
    assert rows["F0: GAN 2014"]["n"] == 1 and rows["C-link: gauss"]["n"] == 1 and rows["C-link: prior"]["n"] == 0

    body = "\n".join(aggregate.main_table_body(cells, 2.0))
    assert "## 未銳利化操作點" in body and body.index("## 未銳利化操作點") < body.index("## 參考列")
    assert "| F0: GAN 2014 (n=1) | ψ = ∞ |" in body and "| C-link: prior | τ = 1 |" in body
    assert "TRTS 由 0.9500 升到 0.9900" in body and "coverage 由 0.950 降到 0.900" in body
    assert "——銳利化讓類別更忠實、但更不多樣（Dhariwal" in body

    # coverage 反而上升時，讀法不能硬寫成肯定句。
    for c in cells:
        if c.get("w") == 2.0:
            c["features"]["prdc"]["coverage"] = 0.97
    body2 = "\n".join(aggregate.main_table_body(cells, 2.0))
    assert "coverage 由 0.950 升到 0.970" in body2 and "不完全一致" in body2

    monkeypatch.setattr(aggregate, "TABLES_DIR", tmp_path)
    csv_path = aggregate.write_unsharpened_csv(aggregate.unsharpened_rows(cells))
    with csv_path.open(encoding="utf-8", newline="") as handle:
        table = {row["label"]: row for row in csv.DictReader(handle)}
    assert (table["baseline"]["knob"], table["baseline"]["knob_value"], table["baseline"]["n_seeds"]) == ("w", "1.0", "3")
    assert table["F: GAN"]["knob_value"] == "inf" and table["C-link: prior"]["tstr_mean"] == ""
