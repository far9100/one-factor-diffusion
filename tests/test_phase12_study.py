# Phase 12 的研究設定（plan.md §3.2、§4.9 Phase 12、§6）：標記檔、預算倍數、150 格的矩陣與 CIFAR-10 的協定取樣器。
"""這一組測試守的是「兩期不要混在一起」。

先導（1× 預算）與研究（2×）用同一套 cell id 文法，而 id 不帶預算：兩期若寫進同一個目錄，
§2.4 第 3 條的「已有 JSON 就跳過」會讓 2× 的主表安靜地沿用 1× 的格位。所以標記檔多帶 `study`
與 `budget_multiplier`，而這裡釘住：標記怎麼讀、profile 怎麼跟著變、矩陣依標記分派、
先導目錄與倉庫根目錄的行為一個字都沒變。
"""

from __future__ import annotations

import json

import pytest

from conftest import load_script
from genlab import registry
from genlab.config import (
    DATASET_ENV,
    DATASET_MARKER,
    RunMarker,
    cifar10_profile,
    default_profile,
    get_profile,
    run_marker,
)
from genlab.matrix import (
    TRAIN_SEEDS,
    build_cifar10_study_matrix,
    build_main_matrix,
    build_matrix,
    build_pilot_matrix,
    cifar10_range_check_cells,
)


def _mark(directory, **values) -> None:
    (directory / DATASET_MARKER).write_text(json.dumps(values), encoding="utf-8")


@pytest.fixture()
def study_dir(tmp_path, monkeypatch):
    _mark(tmp_path, dataset="cifar10", study="main", budget_multiplier=2)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    return tmp_path


def test_marker_defaults_to_the_pilot_and_one_budget(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    assert run_marker() == RunMarker("mnist", "pilot", 1, None)  # 倉庫根目錄：沒有標記檔
    _mark(tmp_path, dataset="cifar10")  # Phase 11 寫的標記檔只有 dataset
    assert run_marker() == RunMarker("cifar10", "pilot", 1, None)
    assert get_profile(False) == cifar10_profile()
    assert len(build_matrix(get_profile(False).evaluation)) == 22  # 先導的 20 格加 DiT 4× 探針的兩格


def test_marker_rejects_values_outside_the_grammar(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    for values, message in (
        ({"dataset": "svhn"}, "資料集"),
        ({"dataset": "cifar10", "study": "ablation"}, "study"),
        ({"dataset": "cifar10", "budget_multiplier": 0}, "budget_multiplier"),
        ({"dataset": "cifar10", "budget_multiplier": 1.5}, "budget_multiplier"),
        ({"dataset": "cifar10", "ae_z_channels": 0}, "ae_z_channels"),
    ):
        _mark(tmp_path, **values)
        with pytest.raises(ValueError, match=message):
            run_marker()


def test_the_budget_multiplier_scales_epochs_and_generator_updates(study_dir) -> None:
    """2 倍預算就是 96 個 epoch、37,440 步（每個 epoch 仍是 390 步）；學習率等配方一個都不動。"""
    profile = get_profile(False)
    one = cifar10_profile()
    assert profile.train.epochs == 2 * one.train.epochs == 96
    assert profile.vae_train.epochs == 96
    assert profile.gan.epochs == 96 and profile.gan.budget_updates == 2 * one.gan.budget_updates == 37_440
    assert profile.gan.budget_updates // profile.gan.epochs == 390
    assert profile.train.lr == one.train.lr and profile.train.ema_decay == one.train.ema_decay
    assert profile.evaluation == one.evaluation and profile.unet == one.unet and profile.dit == one.dit
    assert profile.name == "cifar10_b2"


def test_the_marker_chooses_the_autoencoder_latent(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    _mark(tmp_path, dataset="cifar10", study="main", budget_multiplier=2, ae_z_channels=12)
    profile = get_profile(False)
    assert profile.ae.z_channels == 12 and profile.ae.image_size == 32
    assert cifar10_profile(2).ae.z_channels == 4  # 沒指定時仍是協定值


def test_the_study_matrix_is_the_150_cells_of_section_6(study_dir) -> None:
    cells = build_cifar10_study_matrix(get_profile(False).evaluation)
    assert build_matrix(get_profile(False).evaluation) == cells
    assert len(cells) == 150 and len({c.cell_id for c in cells}) == 150
    counts: dict[tuple, int] = {}
    for cell in cells:
        counts[(cell.model, cell.sampler, cell.steps)] = counts.get((cell.model, cell.sampler, cell.steps), 0) + 1
    # 祖先取樣只在兩個 w（每個三種子），w 網格是 50 步的確定性取樣器
    for model in ("ddpm_unet_pixel", "ddpm_unet_latent", "ddpm_dit_pixel"):
        assert counts[(model, "ancestral", 1000)] == 6
        assert counts[(model, "ddim", 50)] == 18
    assert counts[("fm_unet_pixel", "euler", 50)] == 18
    assert counts[("cvae_bern_pixel_sigma", "prior", 1)] == 15 and counts[("cgan_sn_pixel", "direct", 1)] == 15
    assert sum(1 for c in cells if c.model == "ae_prior_latent") == 9
    assert {c.train_seed for c in cells} == set(TRAIN_SEEDS)
    assert not any(c.model == "cgan_mlp2014_pixel" for c in cells)  # F0 不建
    # 祖先取樣的兩個點就是軸向 A 的比較對象
    ancestral_ws = {c.value for c in cells if c.sampler == "ancestral"}
    assert ancestral_ws == {1.0, get_profile(False).evaluation.w_main}


def test_the_range_check_is_the_24_cells_that_run_first(study_dir) -> None:
    cells = cifar10_range_check_cells(get_profile(False).evaluation)
    assert len(cells) == 24
    assert {c.model for c in cells} == {"ddpm_unet_pixel", "fm_unet_pixel", "ddpm_unet_latent", "ddpm_dit_pixel"}
    assert {c.value for c in cells} == {1.0, get_profile(False).evaluation.w_main}
    assert set(cells) <= set(build_cifar10_study_matrix(get_profile(False).evaluation))


def test_no_study_cell_id_collides_with_a_pilot_cell_id(study_dir) -> None:
    """兩期分目錄的理由：同一個目錄裡，14 個 id 會相撞，而永不覆寫的規則會讓 1× 的格位被當成 2× 的。"""
    pilot = {c.cell_id for c in build_pilot_matrix(cifar10_profile().evaluation)}
    study = {c.cell_id for c in build_cifar10_study_matrix(get_profile(False).evaluation)}
    assert len(pilot & study) == 14  # 事實：所以它們必須在不同的執行目錄
    assert cifar10_profile().train.epochs != get_profile(False).train.epochs


def test_cifar10_uses_the_fifty_step_protocol_samplers(study_dir) -> None:
    cells = registry.protocol_cells()
    assert cells["ddpm_unet_pixel"] == ("ddim", 50)
    assert cells["ddpm_unet_latent"] == ("ddim", 50)
    assert cells["ddpm_dit_pixel"] == ("ddim", 50)
    assert cells["fm_unet_pixel"] == ("euler", 50)
    assert cells["cgan_sn_pixel"] == ("direct", 1)


def test_figures_draw_the_whole_v_series_in_the_study_directory(study_dir) -> None:
    """先導只畫 V2（一個種子、四格），研究有三個種子與整條 w 曲線，V 系列每一張都有輸入。

    釘住的是「先導」與「研究」在圖上的分界：兩者的資料集標記都是 cifar10，只有 `study` 不同，
    所以 `figure_ids` 必須看標記的 `study`，不能只看資料集名字。
    """
    figures = load_script("figures")
    # V13（分支交換的樣本）是 Phase 17 加的，只屬於主資料集目錄；這裡仍是 V1 到 V12 的十二張
    assert figures.figure_ids(None) == [name for name in figures.REGISTRY if name not in figures.PRIMARY_ONLY_FIGURES]
    assert len(figures.figure_ids(None)) == 12 and "V13" not in figures.figure_ids(None)
    assert figures.figure_ids("V4") == ["V4"]


def test_the_repository_root_is_untouched(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    assert get_profile(False) == default_profile()
    assert len(build_matrix(default_profile().evaluation)) == len(build_main_matrix(default_profile().evaluation)) == 153
    assert registry.protocol_cells()["ddpm_unet_pixel"] == ("ancestral", 1000)


# --------------------------------------------------------------------------------------
# 研究主表（plan.md §4.7 第 8 項、§4.10 的 Phase 12 段）
# --------------------------------------------------------------------------------------


def _study_cell(directory, model: str, sampler: str, steps: int, knob: str, value: float, seed: int,
                *, tstr: float, epochs: int = 96, fd: float = 10.0) -> str:
    from genlab.matrix import Cell
    from genlab.utils import write_json

    cell = Cell.of(model, sampler, steps, knob, value, seed)
    write_json(directory / "results/cells" / f"{cell.cell_id}.json", {
        "cell_id": cell.cell_id, "model": model, "axis": cell.axis, "sampler": sampler, "steps": steps,
        "w": cell.w, "train_seed": seed, "valid": True,
        "metadata": {"git_commit": "0" * 40, "config": {"train": {"epochs": epochs}, "data": {"name": "cifar10"}}},
        "generation": {"generation_seconds": 1.0, "nonfinite_count": 0, "max_abs": 1.0},
        # `train_accuracy` 是 F1 最後一個面板（泛化落差）要用的，真實格位一定有；
        # 合成資料少了它會讓 `build_f_series` 在研究目錄的端到端測試裡爆掉。
        "tstr": {"accuracy": tstr, "train_accuracy": tstr + 0.2,
                 "per_class": [tstr] * 10, "confusion": [[1 if i == j else 0 for j in range(10)] for i in range(10)]},
        "trts": {"accuracy": 0.9, "per_class": [0.9] * 10, "confusion": [[1 if i == j else 0 for j in range(10)] for i in range(10)]},
        "features": {"fd": fd, "prdc": {"density": 1.0, "coverage": 0.9, "precision": 0.9, "recall": 0.8}},
        # `hist` 是 F7（最近鄰距離直方圖）要用的，同樣是真實格位一定有的欄位。
        "memorization": {"mem_rate": 0.01, "tau": 4.185, "min_dist": 5.0, "median_dist": 9.0,
                         "hist": [0] * 64, "hist_max": 16.0},
        "efficiency": {"params": 1000, "gflops_forward": 1.0, "nfe": cell.nfe, "train_seconds": 100.0,
                       "gen_seconds": 1.0, "gen_seconds_per_image": 1e-4},
    })
    return cell.cell_id


def test_mrd_follows_its_definition() -> None:
    aggregate = load_script("aggregate")
    assert aggregate.minimum_resolvable_difference(0.01, 3) == pytest.approx(2.776 * 0.01 * (2 / 3) ** 0.5)
    assert aggregate.minimum_resolvable_difference(0.01, 5) == pytest.approx(2.306 * 0.01 * 0.4 ** 0.5)
    assert aggregate.minimum_resolvable_difference(0.01, 3) == pytest.approx(0.02267, abs=1e-5)  # ≈ 2.27 s
    assert aggregate.minimum_resolvable_difference(None, 3) is None
    assert aggregate.minimum_resolvable_difference(0.01, 1) is None
    # 合併的自由度更大時門檻更小：三個種子但九個自由度用 t(0.975, 9→8)
    assert aggregate.minimum_resolvable_difference(0.01, 3, dof=8) < aggregate.minimum_resolvable_difference(0.01, 3)


def test_pooled_seed_std_weights_rows_by_their_degrees_of_freedom() -> None:
    aggregate = load_script("aggregate")
    rows = [
        {"n": 3, "metrics": {"TSTR": (0.7, 0.01)}},
        {"n": 3, "metrics": {"TSTR": (0.6, 0.03)}},
        {"n": 1, "metrics": {"TSTR": (0.5, None)}},  # 只有一個種子：不進合併
    ]
    std, dof = aggregate.pooled_seed_std(rows, "TSTR")
    assert dof == 4
    assert std == pytest.approx(((2 * 0.01 ** 2 + 2 * 0.03 ** 2) / 4) ** 0.5)
    assert aggregate.pooled_seed_std([rows[2]], "TSTR") == (None, 0)


def test_the_seed_std_interval_matches_the_chi_square_table(study_dir) -> None:
    """s 的 95 % 區間（任務 3 與任務 5 要報告的那個）：χ² 分位數自己算，對照教科書的值。"""
    aggregate = load_script("aggregate")
    for p, dof, expected in ((0.975, 2, 7.3778), (0.025, 2, 0.0506), (0.975, 4, 11.1433),
                             (0.025, 4, 0.4844), (0.975, 16, 28.8454), (0.025, 16, 6.9077)):
        assert aggregate.chi2_quantile(p, dof) == pytest.approx(expected, abs=5e-4)
    low, high = aggregate.seed_std_interval(0.01, 2)  # 一列三個種子：0.52 s 到 6.29 s
    assert (low, high) == pytest.approx((0.00521, 0.06285), abs=1e-5)
    low, high = aggregate.seed_std_interval(0.01, 16)  # 合併之後窄得多
    assert (low, high) == pytest.approx((0.00745, 0.01522), abs=1e-5)
    assert aggregate.seed_std_interval(None, 16) == (None, None)


def test_the_study_table_refuses_cells_from_another_budget(study_dir) -> None:
    """兩期分目錄之外的第二道保險：1× 的格位混進 2× 的表，`metadata.config` 說得出來。"""
    aggregate = load_script("aggregate")
    profile = get_profile(False)
    for seed in TRAIN_SEEDS:
        _study_cell(study_dir, "ddpm_unet_pixel", "ddim", 50, "w", 2.0, seed, tstr=0.70)
    _study_cell(study_dir, "fm_unet_pixel", "euler", 50, "w", 2.0, 0, tstr=0.69, epochs=48)  # 先導的預算
    with pytest.raises(SystemExit, match="48 個 epoch"):
        aggregate.write_study_main_table(aggregate.load_cells(), profile)


def test_the_study_table_reports_mean_std_and_mrd(study_dir) -> None:
    aggregate = load_script("aggregate")
    profile = get_profile(False)
    for seed, tstr in zip(TRAIN_SEEDS, (0.700, 0.706, 0.694)):
        _study_cell(study_dir, "ddpm_unet_pixel", "ddim", 50, "w", 2.0, seed, tstr=tstr)
        _study_cell(study_dir, "ddpm_unet_pixel", "ddim", 50, "w", 1.0, seed, tstr=tstr + 0.01)
        _study_cell(study_dir, "fm_unet_pixel", "euler", 50, "w", 2.0, seed, tstr=tstr - 0.02)
        _study_cell(study_dir, "fm_unet_pixel", "euler", 50, "w", 1.0, seed, tstr=tstr - 0.01)
    md_path, csv_path = aggregate.write_study_main_table(aggregate.load_cells(), profile)
    text = md_path.read_text(encoding="utf-8")
    assert "# CIFAR-10 主表" in text and "96 個 epoch" in text
    assert "## 未銳利化操作點" in text and "## 可分辨的差距（MRD" in text
    assert "A: ddim50 (n=3)" in text and "B: euler50 (n=3)" in text
    assert "單一比較" in text and "沒有對比較次數做校正" in text
    assert "軸向 C 的資訊上限" not in text  # 這個目錄還沒有 ae_s0.json 的閘門
    assert csv_path.read_text(encoding="utf-8").startswith("label,model,sampler,steps,w,knob,knob_value,n_seeds,tstr_mean,tstr_std")


def test_study_aggregate_writes_the_main_table_and_a_page_whose_links_resolve(study_dir) -> None:
    """一次 `aggregate.py` 在研究目錄裡就要從 `results/` 重建主表與檢視頁（Phase 12 的驗收之一）。

    釘住整條路徑而不只是表格產生器：先導那條路徑（`pilot_main`）與這條共用很多小節，
    分派錯了、或某個小節在沒有圖錄時丟例外，都只有在真的跑起來時才看得見。
    """
    import re
    from pathlib import Path

    aggregate = load_script("aggregate")
    for seed, tstr in zip(TRAIN_SEEDS, (0.700, 0.706, 0.694)):
        for w in (1.0, 2.0):
            _study_cell(study_dir, "ddpm_unet_pixel", "ddim", 50, "w", w, seed, tstr=tstr)
            _study_cell(study_dir, "fm_unet_pixel", "euler", 50, "w", w, seed, tstr=tstr - 0.02)
    assert aggregate.study_main(False) == 0
    assert sorted(p.name for p in Path("results/tables").iterdir()) == ["main_table.csv", "main_table.md"]
    page = Path("figures/index.html").read_text(encoding="utf-8")
    assert "CIFAR-10 三種子研究" in page and "96 epoch" in page
    for link in re.findall(r'(?:href|src)="([^"]+)"', page):
        assert (Path("figures") / link).exists(), link


def test_the_budget_probe_figure_reads_the_pilot_directory_and_skips_when_it_is_absent(study_dir, tmp_path) -> None:
    """F11 是唯一跨執行目錄讀取的圖：先導目錄不在就跳過，在的話才畫。

    釘住「跳過」這一半特別重要：`build_f_series` 在倉庫根目錄（MNIST）也會呼叫它，
    而那裡沒有 `../cifar10/`，一個沒防呆的 producer 會讓 MNIST 的 `aggregate.py` 整個掛掉。
    """
    from genlab.utils import write_json

    aggregate = load_script("aggregate")
    assert aggregate.make_f11([]) is None  # 先導目錄不存在

    pilot_cells = tmp_path.parent / "cifar10" / "results" / "cells"
    for base in ("ddpm_unet_pixel", "ddpm_dit_pixel"):
        for suffix, tstr in (("", 0.62), ("_b2", 0.66), ("_b4", 0.69)):
            for w in (1.0, 2.0):
                write_json(pilot_cells / f"{base}{suffix}-ddim50-w{w}-s0.json", {
                    "cell_id": f"{base}{suffix}-ddim50-w{w}-s0", "model": f"{base}{suffix}", "valid": True,
                    "tstr": {"accuracy": tstr}, "features": {"fd": 10.0}})
    for seed, tstr in zip(TRAIN_SEEDS, (0.700, 0.706, 0.694)):
        for w in (1.0, 2.0):
            _study_cell(study_dir, "ddpm_unet_pixel", "ddim", 50, "w", w, seed, tstr=tstr)
    record = aggregate.make_f11(aggregate.load_cells())
    assert record["figure_id"] == "F11" and (study_dir / "figures" / record["file"]).exists()
    assert "runs/cifar10/results/cells/" in record["caption"]
    assert len(record["series"]) == 4  # 兩個模型 × 兩個 w


def test_the_axis_c_ceiling_row_appears_when_the_gate_fails(study_dir) -> None:
    from genlab.utils import write_json

    aggregate = load_script("aggregate")
    profile = get_profile(False)
    for seed in TRAIN_SEEDS:
        _study_cell(study_dir, "ddpm_unet_latent", "ddim", 50, "w", 2.0, seed, tstr=0.62)
    write_json(study_dir / "results/train/ae_s0.json", {
        "kind": "autoencoder",
        "gate": {"reconstruction_tstr": 0.67, "real_ceiling": 0.734, "tstr_gap_pp": 6.4,
                 "judge_accuracy_on_reconstructions": 0.667, "judge_gap_pp": 15.5,
                 "reconstruction_fd": 21.3, "passed": False, "enforced": False},
    })
    text = aggregate.write_study_main_table(aggregate.load_cells(), profile)[0].read_text(encoding="utf-8")
    assert "## 軸向 C 的資訊上限（重建閘門未通過）" in text
    assert "21.30" in text and "不是單一變因的比較" in text
