# Phase 16：w、步數與旋鈕的網格在新協定下（plan.md §5 Phase 16、§6、§4.10）。
"""這一組測試守兩件事。

一、矩陣仍然「只往後擴充」：Phase 13–15 的 54 格已經評估過，網格的 102 格接在後面，補完之後主資料集的矩陣就是
Phase 12 研究矩陣的 150 個 id 加上 Phase 14 的 Euler-1000 六格。網格的每一段都只列「還沒有」的旋鈕值——
把 w = 2 或 τ = 1 再列一次，就會出現兩個同 id 的格位，其中一個永遠被當成已完成而跳過。

二、網格畫得出來。CIFAR-10 的 w 網格走 50 步的確定性取樣器，祖先取樣只有 w = 1 與 w_main 兩個點；F 系列如果沿用 MNIST 的
五個主設定（潛空間與 DiT 是祖先取樣），那兩條線就只有兩個點，w 網格一格都進不了圖——Phase 12 的目錄就是這樣。
主資料集的目錄因此走自己的主設定，F9／F10 也改讀 E 在 CIFAR-10 的模型名；其餘目錄的行為一個字都不變。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from conftest import load_script
from genlab import registry
from genlab.config import DATASET_ENV, DATASET_MARKER, cifar10_profile, get_profile
from genlab.matrix import TRAIN_SEEDS, build_cifar10_primary_matrix, build_cifar10_study_matrix, build_matrix
from test_phase15_families import PHASE13_14_IDS, PHASE15_IDS, _write_cell

W_GRID_CONFIGURATIONS = (
    ("ddpm_unet_pixel", "ddim"), ("fm_unet_pixel", "euler"), ("ddpm_unet_latent", "ddim"), ("ddpm_dit_pixel", "ddim"),
)

# Phase 13 到 16 的格位佔矩陣的前 156 個位置；之後的期只往後接（plan.md §6）
PHASE16_END = 156

# Phase 16 的 102 個 id，照它們在矩陣裡的位置
PHASE16_IDS = (
    [f"{model}-{sampler}50-w{w}-s{seed}"
     for model, sampler in W_GRID_CONFIGURATIONS for w in ("1.5", "3.0", "5.0", "8.0") for seed in TRAIN_SEEDS]
    + [f"{model}-{sampler}{steps}-w2.0-s{seed}"
       for model, sampler in W_GRID_CONFIGURATIONS[:2] for steps in (10, 20, 100) for seed in TRAIN_SEEDS]
    + [f"cvae_bern_pixel_sigma-prior1-tau{tau}-s{seed}" for tau in ("0.5", "0.7", "0.85", "1.2") for seed in TRAIN_SEEDS]
    + [f"cvae_bern_pixel_sigma-gmm1-tau1.0-s{seed}" for seed in TRAIN_SEEDS]
    + [f"cgan_sn_pixel-direct1-psi{psi}-s{seed}" for psi in ("0.5", "1.0", "1.5", "2.0") for seed in TRAIN_SEEDS]
    + [f"ae_prior_latent-{sampler}1-tau1.0-s{seed}" for seed in TRAIN_SEEDS for sampler in ("prior", "gauss", "gmm")]
)


@pytest.fixture()
def primary_dir(tmp_path, monkeypatch):
    marker = {"dataset": "cifar10", "study": "primary", "budget_multiplier": 4, "ae_z_channels": 12}
    (tmp_path / DATASET_MARKER).write_text(json.dumps(marker), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    return tmp_path


def _all_cells(directory) -> list[dict]:
    """把整個矩陣寫成合成的格位再讀回來（`aggregate` 的函式吃的就是這種字典）。"""
    aggregate = load_script("aggregate")
    for cell in build_cifar10_primary_matrix(get_profile(False).evaluation):
        _write_cell(directory, cell, tstr=0.60 + 0.006 * cell.train_seed)
    return aggregate.load_cells()


def test_the_first_fifty_four_cells_are_those_of_phases_13_to_15(primary_dir) -> None:
    cells = build_cifar10_primary_matrix(get_profile(False).evaluation)
    assert [c.cell_id for c in cells[:54]] == PHASE13_14_IDS + PHASE15_IDS


def test_phase16_appends_the_grids(primary_dir) -> None:
    """§6 的 Phase 16 表：四個擴散設定的 w 網格、A 與 B 的步數網格、E 的 τ 網格與 gmm、F 的 ψ 網格、C-link。"""
    cells = build_cifar10_primary_matrix(get_profile(False).evaluation)
    assert [c.cell_id for c in cells] == [c.cell_id for c in build_matrix(get_profile(False).evaluation)]
    assert len({c.cell_id for c in cells}) == len(cells)  # 沒有任何一個旋鈕值被列了兩次
    added = cells[54:PHASE16_END]  # Phase 17 的格位接在第 156 格之後（tests/test_phase17_followups.py）
    assert len(cells) >= PHASE16_END and len(added) == 102
    assert [c.cell_id for c in added] == PHASE16_IDS
    axes = {(c.model, c.sampler): c.axis for c in added}
    assert axes == {
        ("ddpm_unet_pixel", "ddim"): "A", ("fm_unet_pixel", "euler"): "B",
        ("ddpm_unet_latent", "ddim"): "C", ("ddpm_dit_pixel", "ddim"): "D",
        ("cvae_bern_pixel_sigma", "prior"): "E", ("cvae_bern_pixel_sigma", "gmm"): "E",
        ("cgan_sn_pixel", "direct"): "F",
        ("ae_prior_latent", "prior"): "C-link", ("ae_prior_latent", "gauss"): "C-link", ("ae_prior_latent", "gmm"): "C-link",
    }
    # 1000 步的取樣器不掃 w（§4.9 Phase 13 第 4 點）：網格裡沒有祖先取樣，也沒有 1000 步的 Euler
    assert all(c.sampler != "ancestral" and c.steps != 1000 for c in added)


def test_the_primary_matrix_is_the_phase12_layout_plus_euler1000(primary_dir) -> None:
    """補完之後：Phase 12 研究矩陣的 150 個 id 全部都在，多出來的只有 Phase 14 的 Euler-1000 六格。"""
    primary = {c.cell_id for c in build_cifar10_primary_matrix(get_profile(False).evaluation)[:PHASE16_END]}
    study = {c.cell_id for c in build_cifar10_study_matrix(cifar10_profile(2, 12).evaluation)}
    assert len(study) == 150 and study <= primary
    assert primary - study == {f"fm_unet_pixel-euler1000-w{w}-s{s}" for w in ("1.0", "2.0") for s in TRAIN_SEEDS}


def test_the_grid_cells_cost_what_their_knobs_say(primary_dir) -> None:
    """步數網格的 NFE 跟著步數走（w_main 有 guidance，兩倍）；一次前向的格位是 1；w 網格都不是主值。"""
    evaluation = get_profile(False).evaluation
    by_id = {c.cell_id: c for c in build_cifar10_primary_matrix(evaluation)}
    assert [by_id[f"ddpm_unet_pixel-ddim{s}-w2.0-s0"].nfe for s in (10, 20, 100)] == [20, 40, 200]
    assert [by_id[f"fm_unet_pixel-euler{s}-w2.0-s0"].nfe for s in (10, 20, 100)] == [20, 40, 200]
    assert by_id["ddpm_dit_pixel-ddim50-w8.0-s0"].nfe == 100
    for cell_id in PHASE16_IDS[66:]:
        assert by_id[cell_id].nfe == 1 and by_id[cell_id].w is None
    assert not any(by_id[cell_id].is_main(evaluation) for cell_id in PHASE16_IDS[:48])
    # ψ 的網格值都是有限的截斷閾值；不截斷的 ψ = ∞ 是 Phase 15 的主值格
    assert all(math.isfinite(by_id[cell_id].value) for cell_id in PHASE16_IDS if cell_id.startswith("cgan_sn_pixel"))
    # `gmm` 與 C-link 沒有旋鈕，id 裡的 tau1.0 只是佔位（§4.8）
    assert by_id["cvae_bern_pixel_sigma-gmm1-tau1.0-s0"].is_main(evaluation)


def test_the_f_series_of_the_primary_directory_follows_its_sampler_protocol(primary_dir) -> None:
    """五個主設定：基準的祖先取樣（兩點）加四條 50 步的線；跨整個 w 網格的每一條都與登錄表的協定取樣器相同。"""
    aggregate = load_script("aggregate")
    evaluation = get_profile(False).evaluation
    assert aggregate.is_primary_directory()
    configurations = aggregate.main_configurations()
    assert [(model, sampler, steps) for _, model, sampler, steps in configurations] == [
        ("ddpm_unet_pixel", "ancestral", 1000), ("ddpm_unet_pixel", "ddim", 50), ("fm_unet_pixel", "euler", 50),
        ("ddpm_unet_latent", "ddim", 50), ("ddpm_dit_pixel", "ddim", 50),
    ]
    assert all(label in aggregate.SERIES_STYLE for label, *_ in configurations)
    protocol = registry.protocol_cells()
    assert all(protocol[model] == (sampler, steps) for _, model, sampler, steps in configurations[1:])

    cells = _all_cells(primary_dir)
    groups = aggregate.group_by_configuration(aggregate.valid_cells(cells))
    assert set(groups["baseline: ancestral1000"]) == {1.0, evaluation.w_main}
    for label in ("A: ddim50", "B: euler50", "C: latent ddim50", "D: DiT ddim50"):
        assert set(groups[label]) == set(evaluation.w_grid), label
        assert all(len(seeds) == 3 for seeds in groups[label].values()), label
    # 潛空間與 DiT 的祖先取樣格位（主表的列）不混進 w 曲線
    assert all(c["sampler"] == "ddim" for by_w in (groups["C: latent ddim50"], groups["D: DiT ddim50"])
               for seeds in by_w.values() for c in seeds)

    record = aggregate.make_f1(cells)
    assert record is not None and (primary_dir / "figures" / record["file"]).exists()
    assert record["caption"].startswith("F1") and "DDIM-50" in record["caption"] and "Euler-50" in record["caption"]


def test_f9_and_f10_draw_the_knob_grids_of_both_families(primary_dir) -> None:
    """E 在 CIFAR-10 是變體 `cvae_bern_pixel_sigma`：F9／F10 要用那個名字才找得到它的 τ 網格；F 沿 ψ 網格，C-link 兩點。"""
    aggregate = load_script("aggregate")
    evaluation = get_profile(False).evaluation
    cells = _all_cells(primary_dir)
    series = {s["label"]: s for s in aggregate.family_series(cells, "tstr.accuracy")}
    assert [value for value, _ in series["E: VAE prior"]["points"]] == sorted(evaluation.tau_grid)
    assert [value for value, _ in series["E: VAE gmm"]["points"]] == [evaluation.tau_main]
    assert [value for value, _ in series["F: GAN"]["points"]] == sorted(evaluation.psi_grid)
    assert math.isinf(series["F: GAN"]["points"][-1][0])
    assert {"C-link gauss", "C-link gmm"} <= set(series) and "F0: MLP GAN 2014" not in series
    assert all(point["n"] == 3 for s in series.values() for _, point in s["points"])
    for label in ("A: ddim50", "B: euler50", "C: latent ddim50", "D: DiT ddim50"):
        assert [value for value, _ in series[label]["points"]] == sorted(evaluation.w_grid), label
    assert [value for value, _ in series["baseline: ancestral1000"]["points"]] == [1.0, evaluation.w_main]

    for make, figure_id in ((aggregate.make_f9, "F9"), (aggregate.make_f10, "F10")):
        record = make(cells)
        assert record is not None and record["figure_id"] == figure_id
        assert (primary_dir / "figures" / record["file"]).exists()
        assert {"E: VAE prior", "E: VAE gmm", "F: GAN", "C: latent ddim50"} <= set(record["series"])
    caption = aggregate.make_f9(cells)["caption"]
    assert "F0" not in caption and "DDIM-50" in caption


def test_the_grids_do_not_enter_the_main_table(primary_dir) -> None:
    """整個矩陣都在時主表仍是十列、每列三個種子：選格位靠 (模型, 取樣器, 步數, 旋鈕值)，網格與 Phase 17 的格位一格都不會被算進去。"""
    aggregate = load_script("aggregate")
    cells = _all_cells(primary_dir)
    assert len(cells) == len(build_cifar10_primary_matrix(get_profile(False).evaluation)) >= PHASE16_END
    text = aggregate.write_study_main_table(cells, get_profile(False))[0].read_text(encoding="utf-8")
    main = text[:text.index("## 參考列")]
    unsharpened = text[text.index("## 未銳利化操作點"):text.index("## 可分辨的差距")]
    for label, *_ in aggregate.CIFAR10_PRIMARY_ROWS:
        assert f"| {label} (n=3) |" in main, label
    for label, *_ in aggregate.CIFAR10_PRIMARY_CONFIGURATIONS:
        assert f"| {label} (n=3) | w = 1 |" in unsharpened, label
    assert "(n=6)" not in text and "(n=12)" not in text and "C-link" not in text
    assert "| 36 |" in text[text.index("## 可分辨的差距"):]  # 自由度不因為網格而改變


def test_the_other_directories_keep_the_mnist_configurations(tmp_path, monkeypatch) -> None:
    """倉庫根目錄、先導與 Phase 12 的目錄：F 系列的主設定、家族清單與圖說都維持原樣（§4.10）。"""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    aggregate = load_script("aggregate")
    markers = (None, {"dataset": "cifar10"}, {"dataset": "cifar10", "study": "main", "budget_multiplier": 2, "ae_z_channels": 12})
    for marker in markers:
        if marker is not None:
            (tmp_path / DATASET_MARKER).write_text(json.dumps(marker), encoding="utf-8")
        assert not aggregate.is_primary_directory()
        assert aggregate.main_configurations() is aggregate.MAIN_CONFIGURATIONS
        assert aggregate.family_series_table() is aggregate.FAMILY_SERIES
        assert aggregate.protocol_caption() == ""
    assert [label for label, *_ in aggregate.MAIN_CONFIGURATIONS] == ["baseline", "A: ddim50", "B: euler50", "C: latent", "D: DiT"]


def test_the_primary_page_does_not_borrow_pilot_or_mnist_sentences(primary_dir) -> None:
    """主資料集的表與頁不沿用先導或 MNIST 的句子（2026-10-05 的圖說修正）。

    修正前：主表把 recall 的定義寫成 precision 的；格位瀏覽器沿用先導的「這個目錄只畫 V2」、不連 V11／V12；
    進度那一段把這個目錄的格位叫做先導格位；CIFAR-10 不建 F0，檢視頁卻留著一個「尚未產生」的 F0 小節。
    """
    aggregate = load_script("aggregate")
    profile = get_profile(False)
    cells = _all_cells(primary_dir)

    table = aggregate.write_study_main_table(cells, profile)[0].read_text(encoding="utf-8")
    # 合成的格位每一列的 coverage 與 recall 都相同，表裡是「同一個排序」那一句；定義那一句在 test_aggregate_final.py 另外釘。
    assert "recall 問生成樣本" not in table
    assert "沒有第二個取樣器" not in table and "重建閘門的 judge 那一半只記錄" in table

    assert "先導格位" not in aggregate.pilot_progress_paragraph(cells, profile)
    index = aggregate.build_study_index(cells, profile)
    assert "只畫 V2" not in index and "V11 是 judge 讀錯的影像" in index
    assert "先導格位" not in index
    # 矩陣裡沒有的軸向不出小節；有的軸向（還沒畫圖）照舊標「尚未產生」。
    assert "診斷 F0" not in index and "設定 F：GAN" in index and "尚未產生" in index


def test_v11_caption_reports_the_total_when_the_stored_errors_are_truncated() -> None:
    """`trts.errors` 只留前 48 筆；判錯的總數由混淆矩陣對角線以外的和給，超過留下的筆數時圖說要講出來。"""
    figures = load_script("figures")
    confusion = [[1000 if i == j else 0 for j in range(10)] for i in range(10)]
    confusion[0][0], confusion[0][1] = 900, 100
    text = figures.failure_count_text({"trts": {"confusion": confusion}}, 48)
    assert text.startswith("judge 判錯的影像共 100 張，紀錄只留依索引排序的前 48 張")
    confusion[0][0], confusion[0][1] = 990, 10
    assert figures.failure_count_text({"trts": {"confusion": confusion}}, 10) == "judge 判錯的 10 張，"
    # 舊格位沒有混淆矩陣時退回留下的筆數，不報一個算不出來的總數。
    assert figures.failure_count_text({"trts": {}}, 7) == "judge 判錯的 7 張，"


def test_the_tracked_primary_captions_carry_no_mnist_only_text() -> None:
    """追蹤中的主資料集圖說（`runs/cifar10_primary/figures/figures_log.json`）不帶只對 MNIST 成立的字樣。

    圖說的模板多數寫於 MNIST 階段，Phase 13 到 16 產生的頁面曾原樣印出「60,000 張訓練影像」「四個潛碼通道（7×7）」
    「只低 0.03 pp」這些句子（2026-10-05 重產生時改掉）。這條測試讀的是倉庫裡的紀錄：之後若有人把資料集專屬的句子
    寫回共用的模板並在這個目錄重跑，這裡會擋下來。
    """
    root = Path(__file__).resolve().parent.parent
    log = json.loads((root / "runs" / "cifar10_primary" / "figures" / "figures_log.json").read_text(encoding="utf-8"))
    captions = [record["caption"] for records in log["figures"].values() for record in records]
    assert len(captions) >= 216  # V 系列 206 張加 F1–F10
    for needle in ("MNIST", "筆畫", "字形", "60,000", "(4, 7, 7)", "7×7", "0.03 pp", "20 步就飽和"):
        hits = [caption[:40] for caption in captions if needle in caption]
        assert not hits, f"{needle!r} 出現在 {len(hits)} 則圖說裡，例如：{hits[0]}"
