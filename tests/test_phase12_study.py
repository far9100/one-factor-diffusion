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


def test_the_repository_root_is_untouched(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    assert get_profile(False) == default_profile()
    assert len(build_matrix(default_profile().evaluation)) == len(build_main_matrix(default_profile().evaluation)) == 153
    assert registry.protocol_cells()["ddpm_unet_pixel"] == ("ancestral", 1000)
