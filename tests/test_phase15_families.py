# Phase 15：軸向 C 與 E、F 兩個家族在新協定下（plan.md §5 Phase 15、§6）。
"""這一組測試守的仍然是「只往後擴充，不動前面」，再加上兩個家族特有的三件事。

Phase 15 把潛空間（軸向 C）的 12 格與 VAE、GAN 各 3 格接在 Phase 13–14 的 36 格之後。那 36 格已經評估過、有 JSON，
`run_matrix.py` 靠 id 跳過它們：id 或位置一動，已經花掉的 GPU-小時會被當成缺格重跑。

兩個家族與擴散設定不同的地方各有一條測試：它們是一次前向（NFE 1、沒有第二個取樣器，主表各一列）；
主值同時是旋鈕的恆等值（所以 w = 1 那張表不重複它們）；E 在 CIFAR-10 是 §6 的變體 `cvae_bern_pixel_sigma`，
訓練摘要在消融的訓練目錄，重現腳本要到那裡找它，而且兩個家族的預算欄位（`vae_train`、`gan`）也要跟著放大到 4×。
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import load_script
from genlab import registry
from genlab.config import DATASET_ENV, DATASET_MARKER, cifar10_profile, get_profile
from genlab.matrix import (
    TRAIN_SEEDS,
    build_cifar10_primary_matrix,
    build_cifar10_study_matrix,
    build_matrix,
    unsharpened_knob_value,
)

ROOT = Path(__file__).resolve().parents[1]

# Phase 13 與 14 的 36 個 id，照它們在矩陣裡的位置（每個模型先 50 步再 1000 步，w 由小到大，種子 0／1／2）
PHASE13_14_IDS = [
    f"{model}-{sampler}{steps}-w{w}-s{seed}"
    for model, samplers in (
        ("ddpm_unet_pixel", (("ddim", 50), ("ancestral", 1000))),
        ("fm_unet_pixel", (("euler", 50), ("euler", 1000))),
        ("ddpm_dit_pixel", (("ddim", 50), ("ancestral", 1000))),
    )
    for sampler, steps in samplers
    for w in ("1.0", "2.0")
    for seed in TRAIN_SEEDS
]

# Phase 15 的 18 個 id：潛空間同樣的兩個取樣器 × 兩個 w，然後 E、F 各在旋鈕的主值上
PHASE15_IDS = (
    [
        f"ddpm_unet_latent-{sampler}{steps}-w{w}-s{seed}"
        for sampler, steps in (("ddim", 50), ("ancestral", 1000))
        for w in ("1.0", "2.0")
        for seed in TRAIN_SEEDS
    ]
    + [f"cvae_bern_pixel_sigma-prior1-tau1.0-s{seed}" for seed in TRAIN_SEEDS]
    + [f"cgan_sn_pixel-direct1-psiinf-s{seed}" for seed in TRAIN_SEEDS]
)


@pytest.fixture()
def primary_dir(tmp_path, monkeypatch):
    marker = {"dataset": "cifar10", "study": "primary", "budget_multiplier": 4, "ae_z_channels": 12}
    (tmp_path / DATASET_MARKER).write_text(json.dumps(marker), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    return tmp_path


def test_the_first_thirty_six_cells_are_those_of_phases_13_and_14(primary_dir) -> None:
    cells = build_cifar10_primary_matrix(get_profile(False).evaluation)
    assert [c.cell_id for c in cells[:36]] == PHASE13_14_IDS


def test_phase15_appends_axis_c_and_the_two_families(primary_dir) -> None:
    """§6 的 Phase 15 表：潛空間 × 兩個協定取樣器 × w ∈ {1, w_main}，E 與 F 各在主值，全部三個種子。

    Phase 16 把網格接在後面（總數由 `test_phase16_grids.py` 釘住），這裡看的是前 54 格。
    """
    cells = build_cifar10_primary_matrix(get_profile(False).evaluation)[:54]
    assert build_matrix(get_profile(False).evaluation)[:54] == cells
    assert len({c.cell_id for c in cells}) == 54
    added = cells[36:]
    assert [c.cell_id for c in added] == PHASE15_IDS
    assert {c.axis for c in added if c.model == "ddpm_unet_latent"} == {"C"}
    assert {c.axis for c in added if c.model == "cvae_bern_pixel_sigma"} == {"E"}
    assert {c.axis for c in added if c.model == "cgan_sn_pixel"} == {"F"}
    # 主表用得到的 54 格裡沒有 F0、C-link，也沒有 E 的 gmm 取樣器（C-link 與 gmm 是 Phase 16 的格位）
    assert {c.model for c in cells} == {
        "ddpm_unet_pixel", "fm_unet_pixel", "ddpm_dit_pixel", "ddpm_unet_latent", "cvae_bern_pixel_sigma", "cgan_sn_pixel",
    }
    assert {c.sampler for c in cells} == {"ddim", "ancestral", "euler", "prior", "direct"}


def test_the_families_are_one_shot_and_sit_at_their_unsharpened_point(primary_dir) -> None:
    """E、F 的 NFE 是 1、沒有 w；它們的主值（τ_main、ψ_main）就是旋鈕的恆等值，所以主表那一列已經是未銳利化點。"""
    evaluation = get_profile(False).evaluation
    by_id = {c.cell_id: c for c in build_cifar10_primary_matrix(evaluation)}
    for cell_id in PHASE15_IDS[12:]:
        cell = by_id[cell_id]
        assert cell.nfe == 1 and cell.steps == 1 and cell.w is None
        assert cell.is_main(evaluation) and cell.value == unsharpened_knob_value(cell.knob)
    # 潛空間與其他擴散設定同一套 NFE：w = 1 省掉無條件那一次前向（§4.2）
    assert by_id["ddpm_unet_latent-ddim50-w1.0-s0"].nfe == 50
    assert by_id["ddpm_unet_latent-ddim50-w2.0-s0"].nfe == 100
    assert by_id["ddpm_unet_latent-ancestral1000-w1.0-s0"].nfe == 1000
    assert by_id["ddpm_unet_latent-ancestral1000-w2.0-s0"].nfe == 2000


def test_every_phase15_id_is_also_in_phase12s_matrix(primary_dir) -> None:
    """18 個 id 全部也在 Phase 12 的研究矩陣裡，而兩期的預算與 judge 都不同——cell id 不帶預算，所以主資料集自成一個目錄。"""
    study = {c.cell_id for c in build_cifar10_study_matrix(cifar10_profile(2, 12).evaluation)}
    assert set(PHASE15_IDS) <= study
    assert get_profile(False).train.epochs == 192 and cifar10_profile(2, 12).train.epochs == 96


def test_every_recipe_of_phase15_has_the_phase13_budget(primary_dir) -> None:
    """§4.9 Phase 13 第 1 點「for every recipe」：VAE 與 GAN 的預算欄位不是 `train`，也要是 192 個 epoch／74,880 次更新。

    放大的只有預算：把 epoch 數換回 Phase 12 的值，三個配方就與 Phase 12 的逐欄相同。
    """
    profile = get_profile(False)
    study = cifar10_profile(2, 12)
    # 潛空間：共用的 TrainConfig，自編碼器是 z_ch = 12 的那一個
    assert profile.train.epochs == 192 and profile.ae.z_channels == 12
    assert replace(profile.train, epochs=96) == study.train
    # E：高斯似然配灰階的變體，走 vae_train
    vae_profile = registry.config_for("cvae_bern_pixel_sigma", profile)
    assert (vae_profile.vae.likelihood, vae_profile.vae.data) == ("gaussian", "grey")
    assert vae_profile.vae_train.epochs == 192
    assert replace(vae_profile.vae_train, epochs=96) == study.vae_train
    assert vae_profile.vae == registry.config_for("cvae_bern_pixel_sigma", study).vae
    # F：預算以 G 的更新數計，一個 epoch 仍是 390 次
    assert profile.gan.epochs == 192 and profile.gan.budget_updates == 74_880
    assert profile.gan.budget_updates // profile.gan.epochs == 390
    assert replace(profile.gan, epochs=96, budget_updates=37_440) == study.gan


def test_the_main_table_rows_follow_the_axes_and_match_the_matrix() -> None:
    """主表十列照軸向排（基準、A、B、C、D、E、F）；前八列是擴散設定，也是 w = 1 那張表的列組。"""
    aggregate = load_script("aggregate")
    rows = aggregate.CIFAR10_PRIMARY_ROWS
    assert [label for label, *_ in rows] == [
        "baseline: ancestral1000", "A: ddim50", "B: euler1000", "B: euler50",
        "C: latent ancestral1000", "C: latent ddim50", "D: DiT ancestral1000", "D: DiT ddim50",
        "E: VAE", "F: GAN",
    ]
    assert aggregate.CIFAR10_PRIMARY_CONFIGURATIONS == rows[:8]
    assert all(sampler in ("ancestral", "ddim", "euler") for _, _, sampler, _ in aggregate.CIFAR10_PRIMARY_CONFIGURATIONS)
    assert rows[8:] == [("E: VAE", "cvae_bern_pixel_sigma", "prior", 1), ("F: GAN", "cgan_sn_pixel", "direct", 1)]
    # 主表的列就是 Phase 13–15 那 54 格的 (模型, 取樣器, 步數)；Phase 16 的網格不進主表
    matrix = build_cifar10_primary_matrix(cifar10_profile(4, 12).evaluation)[:54]
    assert {(model, sampler, steps) for _, model, sampler, steps in rows} == {(c.model, c.sampler, c.steps) for c in matrix}


def _write_cell(directory, cell, *, tstr: float) -> None:
    """一格合成的主資料集格位：`write_study_main_table` 讀得到的欄位，預算是那個模型在主資料集目錄該有的

    （Phase 13 的 192 個 epoch；Phase 18 的預算探針是它們自己覆寫的 384）。
    """
    from genlab import registry
    from genlab.config import cifar10_primary_profile
    from genlab.utils import write_json

    epochs = registry.config_for(cell.model, cifar10_primary_profile()).train.epochs
    identity = [[1 if i == j else 0 for j in range(10)] for i in range(10)]
    write_json(directory / "results/cells" / f"{cell.cell_id}.json", {
        "cell_id": cell.cell_id, "model": cell.model, "axis": cell.axis, "sampler": cell.sampler, "steps": cell.steps,
        "w": cell.w, "knob": cell.knob, "knob_value": cell.knob_value_json, "train_seed": cell.train_seed, "valid": True,
        "metadata": {"git_commit": "0" * 40, "config": {"train": {"epochs": epochs}, "data": {"name": "cifar10"}}},
        "generation": {"generation_seconds": 1.0, "nonfinite_count": 0, "max_abs": 1.0},
        "tstr": {"accuracy": tstr, "train_accuracy": tstr + 0.2, "per_class": [tstr] * 10, "confusion": identity},
        "trts": {"accuracy": 0.9, "per_class": [0.9] * 10, "confusion": identity},
        "features": {"fd": 5.0, "prdc": {"density": 1.0, "coverage": 0.9, "precision": 0.9, "recall": 0.8}},
        "memorization": {"mem_rate": 0.01, "tau": 4.185, "min_dist": 5.0, "median_dist": 9.0, "hist": [0] * 64},
        "efficiency": {"params": 1000, "gflops_forward": 1.0, "nfe": cell.nfe, "train_seconds": 100.0,
                       "gen_seconds": 1.0, "gen_seconds_per_image": 1e-4},
    })


def test_the_primary_table_gives_each_family_one_row_and_keeps_w1_for_the_diffusion_rows(primary_dir) -> None:
    """主表的 54 格都在時：主表十列（E、F 帶自己的旋鈕），w = 1 那張表只有八個擴散列，MRD 合併主表全部的列。"""
    aggregate = load_script("aggregate")
    evaluation = get_profile(False).evaluation
    for cell in build_cifar10_primary_matrix(evaluation)[:54]:
        _write_cell(primary_dir, cell, tstr=0.60 + 0.006 * cell.train_seed)
    md_path, csv_path = aggregate.write_study_main_table(aggregate.load_cells(), get_profile(False))
    text = md_path.read_text(encoding="utf-8")
    main = text[:text.index("## 參考列")]
    unsharpened = text[text.index("## 未銳利化操作點"):text.index("## 可分辨的差距")]

    assert "擴散設定 w = 2、E τ = 1、F ψ = ∞" in main.splitlines()[0]
    for label, knob in (
        ("baseline: ancestral1000", "w = 2"), ("C: latent ancestral1000", "w = 2"), ("C: latent ddim50", "w = 2"),
        ("D: DiT ddim50", "w = 2"), ("E: VAE", "τ = 1"), ("F: GAN", "ψ = ∞"),
    ):
        assert f"| {label} (n=3) | {knob} |" in main, label
    # 列序照軸向：C 的兩列在 B 與 D 之間
    order = [main.index(f"| {label} (n=3)") for label in ("B: euler50", "C: latent ancestral1000", "D: DiT ancestral1000", "E: VAE")]
    assert order == sorted(order)
    # 表頭說明家族各一列、軸向 C 共用自編碼器
    assert "各只有一列" in main and "ae_s0" in main

    for label in ("baseline: ancestral1000", "C: latent ancestral1000", "C: latent ddim50", "D: DiT ddim50"):
        assert f"| {label} (n=3) | w = 1 |" in unsharpened, label
    assert "| E: VAE" not in unsharpened and "| F: GAN" not in unsharpened
    assert "C-link" not in text

    # 合併的自由度：八個擴散列 × 兩張表 × 2，加上 E、F 各 2
    assert "| 36 |" in text[text.index("## 可分辨的差距"):]
    # 重建閘門的摘要不在這個暫存目錄，「資訊上限」那一節不出現
    assert "軸向 C 的資訊上限" not in text

    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["label"] for row in rows] == [label for label, *_ in aggregate.CIFAR10_PRIMARY_ROWS]
    by_label = {row["label"]: row for row in rows}
    assert (by_label["E: VAE"]["knob"], by_label["E: VAE"]["knob_value"], by_label["E: VAE"]["w"]) == ("tau", "1.0", "")
    assert (by_label["F: GAN"]["knob"], by_label["F: GAN"]["knob_value"], by_label["F: GAN"]["w"]) == ("psi", "inf", "")
    assert by_label["C: latent ddim50"]["w"] == "2.0" and by_label["C: latent ddim50"]["n_seeds"] == "3"


def test_reproduce_finds_each_recipe_in_its_own_summary_directory() -> None:
    """`PRIMARY_RUNS` 的每一行是「模型 摘要目錄」：目錄要與登錄表說的相同，E 是變體，摘要在消融的訓練目錄。

    目錄寫錯的後果是安靜的：`train_one` 找不到摘要，就把已經訓練好的網路當成沒訓練過、整個重訓並覆寫。
    """
    text = (ROOT / "scripts" / "reproduce.sh").read_text(encoding="utf-8")
    block = re.search(r"^PRIMARY_RUNS=\(\n(.*?)^\)", text, re.MULTILINE | re.DOTALL).group(1)
    entries = [tuple(line.strip().strip('"').split()) for line in block.splitlines() if line.strip()]
    matrix = build_cifar10_primary_matrix(cifar10_profile(4, 12).evaluation)
    # 矩陣裡有自己網路的模型；Phase 16 的 C-link 讀自編碼器，沒有訓練摘要
    trained = [name for name in dict.fromkeys(c.model for c in matrix) if registry.train_summary_path(name, 0) is not None]
    assert [name for name, _ in entries] == trained
    for name, directory in entries:
        assert registry.train_summary_path(name, 0).parent.as_posix() == directory, name
    assert dict(entries)["cvae_bern_pixel_sigma"] == "results/phase8/ablation/train"
