# Phase 13：CIFAR-10 當主資料集（plan.md §3.2、§4.9 Phase 13、§6）。
"""這一組測試守的是「重訂協定」這件事本身。

Phase 11／12 的 CIFAR-10 借用 MNIST 的協定常數：預算是為了湊 MNIST 的步數、judge 的 99 % 門檻與
自編碼器的 1.0／0.5 pp 門檻都是 MNIST 值，兩個閘門在 CIFAR-10 上乾脆關掉只記錄。Phase 13 把它們
依 CIFAR-10 重訂並重新打開，所以這裡釘住：新的門檻真的會擋、預算真的是 74,880 步、矩陣的前 12 格是哪些（Phase 14 到 16 往後附加到 156 格），
以及**倉庫根目錄與既有兩個 CIFAR-10 目錄的行為一個字都沒變**。
"""

from __future__ import annotations

import json

import pytest

from conftest import load_script
from genlab.config import (
    DATASET_ENV,
    DATASET_MARKER,
    RunMarker,
    cifar10_primary_profile,
    cifar10_profile,
    default_profile,
    get_profile,
    run_marker,
)
from genlab.matrix import (
    TRAIN_SEEDS,
    build_cifar10_primary_matrix,
    build_cifar10_study_matrix,
    build_main_matrix,
    build_matrix,
    build_pilot_matrix,
)


def _mark(directory, **values) -> None:
    (directory / DATASET_MARKER).write_text(json.dumps(values), encoding="utf-8")


@pytest.fixture()
def primary_dir(tmp_path, monkeypatch):
    _mark(tmp_path, dataset="cifar10", study="primary", budget_multiplier=4, ae_z_channels=12)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    return tmp_path


def test_the_marker_accepts_primary_and_resolves_the_phase13_profile(primary_dir) -> None:
    assert run_marker() == RunMarker("cifar10", "primary", 4, 12)
    assert get_profile(False) == cifar10_primary_profile(4, 12)


def test_the_budget_is_four_times_the_pilot(primary_dir) -> None:
    """§4.9 Phase 13 第 1 點：192 個 epoch＝74,880 步，每個 epoch 仍是 390 步。"""
    profile = get_profile(False)
    assert profile.train.epochs == 192
    assert profile.train.epochs * 390 == 74_880
    assert profile.gan.budget_updates == 18_720 * 4
    # 放大的只有預算：學習率、EMA、批次大小與評估常數一個都不動。
    pilot = cifar10_profile()
    assert (profile.train.lr, profile.train.ema_decay, profile.train.batch_size) == (
        pilot.train.lr, pilot.train.ema_decay, pilot.train.batch_size)
    assert profile.evaluation == pilot.evaluation


def test_both_gates_are_reopened_with_cifar10_thresholds(primary_dir) -> None:
    """§4.9 Phase 13 第 2、3 點：judge 的門檻 0.80 會擋；自編碼器的 TSTR 差 1.5 pp 會擋、judge 差只記錄。

    這是 Phase 13 與 Phase 12 最實質的差別：Phase 11／12 兩個閘門都關著（只記錄），
    一個明顯變差的 judge 會安靜地換掉整個特徵空間。
    """
    profile = get_profile(False)
    assert profile.judge.min_test_accuracy == 0.80
    assert profile.judge.enforce_min_accuracy is True
    assert profile.ae_train.enforce_gate is True
    assert profile.ae_train.gate_tstr_pp == 1.5
    assert profile.ae_train.gate_judge_enforced is False
    # Phase 12 的目錄仍然兩個都不擋
    study = cifar10_profile(2, 12)
    assert study.judge.enforce_min_accuracy is False and study.ae_train.enforce_gate is False


def test_the_primary_matrix_is_the_twelve_baseline_cells(primary_dir) -> None:
    """§6 的 Phase 13 矩陣：一個模型 × 兩個協定取樣器 × w ∈ {1, w_main} × 三個種子。

    Phase 14 把軸向 B 與 D 接在後面（總數由 `test_phase14_axes.py` 釘住），這裡看的是 Phase 13 那 12 格。
    """
    cells = build_cifar10_primary_matrix(get_profile(False).evaluation)[:12]
    assert build_matrix(get_profile(False).evaluation)[:12] == cells
    assert {c.model for c in cells} == {"ddpm_unet_pixel"}
    assert {(c.sampler, c.steps) for c in cells} == {("ddim", 50), ("ancestral", 1000)}
    assert {c.w for c in cells} == {1.0, 2.0}
    assert {c.train_seed for c in cells} == set(TRAIN_SEEDS)
    # 兩個取樣器在同一組權重上，就是軸向 A 的比較
    assert {c.axis for c in cells} == {"A", "baseline"}


def test_primary_cell_ids_collide_with_phase12_which_is_why_it_has_its_own_directory(primary_dir) -> None:
    """Phase 13 的 12 個 id 全部也在 Phase 12 的矩陣裡——預算與 judge 都不同，所以必須分目錄。"""
    primary = {c.cell_id for c in build_cifar10_primary_matrix(get_profile(False).evaluation)[:12]}
    study = {c.cell_id for c in build_cifar10_study_matrix(cifar10_profile(2, 12).evaluation)}
    assert primary <= study and len(primary) == 12
    assert get_profile(False).train.epochs != cifar10_profile(2, 12).train.epochs


def test_the_older_directories_are_untouched(tmp_path, monkeypatch) -> None:
    """倉庫根目錄（MNIST）、先導（22 格）與 Phase 12 的研究（150 格）行為不變。"""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    assert get_profile(False) == default_profile()
    assert len(build_matrix(default_profile().evaluation)) == len(build_main_matrix(default_profile().evaluation)) == 153

    _mark(tmp_path, dataset="cifar10")
    assert len(build_matrix(cifar10_profile().evaluation)) == len(build_pilot_matrix(cifar10_profile().evaluation)) == 22

    _mark(tmp_path, dataset="cifar10", study="main", budget_multiplier=2)
    assert len(build_matrix(get_profile(False).evaluation)) == 150


def test_the_main_table_uses_both_sampler_rows(primary_dir) -> None:
    """§4.9 Phase 13 第 4 點：主表每個設定兩列（50 步與 1000 步），不是 Phase 12 的九列；基準的兩列在最前面。"""
    aggregate = load_script("aggregate")
    assert [label for label, *_ in aggregate.CIFAR10_PRIMARY_ROWS[:2]] == ["baseline: ancestral1000", "A: ddim50"]
    assert all(model == "ddpm_unet_pixel" for _, model, _, _ in aggregate.CIFAR10_PRIMARY_ROWS[:2])


def _primary_cell(directory, sampler: str, steps: int, w: float, seed: int, *, tstr: float) -> None:
    """一格合成的主資料集格位：`write_study_main_table` 讀得到的欄位，預算是 Phase 13 的 192 個 epoch。"""
    from genlab.matrix import Cell
    from genlab.utils import write_json

    cell = Cell("ddpm_unet_pixel", sampler, steps, w, seed)
    identity = [[1 if i == j else 0 for j in range(10)] for i in range(10)]
    write_json(directory / "results/cells" / f"{cell.cell_id}.json", {
        "cell_id": cell.cell_id, "model": cell.model, "axis": cell.axis, "sampler": sampler, "steps": steps,
        "w": w, "train_seed": seed, "valid": True,
        "metadata": {"git_commit": "0" * 40, "config": {"train": {"epochs": 192}, "data": {"name": "cifar10"}}},
        "generation": {"generation_seconds": 1.0, "nonfinite_count": 0, "max_abs": 1.0},
        "tstr": {"accuracy": tstr, "train_accuracy": tstr + 0.2, "per_class": [tstr] * 10, "confusion": identity},
        "trts": {"accuracy": 0.9, "per_class": [0.9] * 10, "confusion": identity},
        "features": {"fd": 5.0, "prdc": {"density": 1.0, "coverage": 0.9, "precision": 0.9, "recall": 0.8}},
        "memorization": {"mem_rate": 0.01, "tau": 4.185, "min_dist": 5.0, "median_dist": 9.0, "hist": [0] * 64},
        "efficiency": {"params": 1000, "gflops_forward": 1.0, "nfe": cell.nfe, "train_seconds": 100.0,
                       "gen_seconds": 1.0, "gen_seconds_per_image": 1e-4},
    })


def test_the_primary_table_describes_only_the_rows_it_has(primary_dir) -> None:
    """未銳利化那一節的說明只講這個目錄的列組：Phase 13 任務 6 之前它照抄 Phase 12，提到這裡沒有的 C-link。

    Phase 15 起列組裡有 E 與 F（各一列，在主表），所以說明會提到它們；C-link 仍然不在這個目錄。
    這裡只寫了基準的格位：還沒評估的列顯示「—」，合併的自由度只算有資料的列。
    """
    aggregate = load_script("aggregate")
    for seed, tstr in zip(TRAIN_SEEDS, (0.700, 0.706, 0.694)):
        for sampler, steps in (("ddim", 50), ("ancestral", 1000)):
            for w in (1.0, 2.0):
                _primary_cell(primary_dir, sampler, steps, w, seed, tstr=tstr)
    text = aggregate.write_study_main_table(aggregate.load_cells(), get_profile(False))[0].read_text(encoding="utf-8")
    header = text[:text.index("## 參考列")]
    unsharpened = text[text.index("## 未銳利化操作點"):text.index("## 可分辨的差距")]
    assert "baseline: ancestral1000 (n=3)" in unsharpened and "A: ddim50 (n=3)" in unsharpened
    assert "C-link" not in unsharpened and "C-link" not in header
    # w = 1 那張表只有擴散列：E、F 的主值就是恆等值，它們的列只在主表
    assert "| E: VAE" not in unsharpened and "| F: GAN" not in unsharpened
    assert "| E: VAE |" in header and "| F: GAN |" in header
    # 表頭說明效率欄取的是種子 0 那一格（wall-clock，不是三種子的平均）
    assert "種子 0" in header
    assert "192 個 epoch" in text and "| 8 |" in text  # 四列 × 兩個自由度 = 合併的自由度 8
