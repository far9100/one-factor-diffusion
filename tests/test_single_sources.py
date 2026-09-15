# Phase 9 任務 7：同一條規則只寫在一個地方（plan.md §2.2 第 4 條的精神）。
"""GAN 的設定區塊、GAN 輸出到像素的轉換、訓練種子的清單、F 圖的 w 與直方圖邊界、評估秒數的估計：這幾件事原本各自在
兩三個地方寫一次，改了一處忘了另一處只會安靜地錯。這裡釘住它們只有一個出處，或兩個出處彼此一致。
"""

from __future__ import annotations

import inspect
from datetime import datetime, timedelta, timezone

import pytest

from conftest import load_script
from genlab import registry
from genlab.config import default_profile, smoke_profile
from genlab.matrix import make_cell_id
from genlab.utils import write_json


def test_the_gan_config_rule_lives_in_the_registry() -> None:
    profile = default_profile()
    assert registry.gan_config_for("cgan_mlp2014_pixel", profile) is profile.gan2014
    assert registry.gan_config_for("cgan_mlp2014_pixel_adam", profile) is profile.gan2014
    assert registry.gan_config_for("cgan_sn_pixel", profile) is profile.gan
    assert registry.gan_config_for("cgan_sn_pixel_nosn", profile) is profile.gan
    train_gan = load_script("train_gan")
    assert train_gan.gan_config("cgan_mlp2014_pixel_r1", profile) is profile.gan2014
    assert "profile.gan2014 if" not in inspect.getsource(train_gan)


def test_each_gan_pixel_transform_agrees_with_its_generator_output_range() -> None:
    """`registry` 的 `pixel_transform` 與 `training_gan.to_pixels` 讀的 `output_range` 是同一件事的兩個寫法，必須一致。"""
    from genlab.nn.gan import build_generator

    profile = smoke_profile()
    for name in ("cgan_sn_pixel", "cgan_mlp2014_pixel"):
        generator = build_generator(registry.gan_config_for(name, profile))
        assert (registry.spec(name).pixel_transform == "unit_to_signed") == (generator.output_range == "unit"), name


@pytest.mark.parametrize("name", ["train", "train_ae", "train_vae", "train_gan"])
def test_training_scripts_take_their_seed_choices_from_the_matrix(name: str) -> None:
    source = inspect.getsource(load_script(name))
    assert "choices=[0, 1, 2]" not in source and "choices=list(TRAIN_SEEDS)" in source


def test_train_py_takes_its_loss_from_the_registry() -> None:
    """Phase 10 任務 1：擴散的訓練損失只寫在 `registry.training_loss_fn`，`train.py` 不再自己組。"""
    source = inspect.getsource(load_script("train"))
    assert "registry.training_loss_fn(" in source and "def pixel_loss_fn" not in source


def test_env_check_uses_the_shared_console_and_numerics_helpers() -> None:
    source = inspect.getsource(load_script("env_check"))
    assert "def _force_utf8_console" not in source and "setup_numerics()" in source


def test_f_series_captions_follow_w_main(tmp_path, monkeypatch) -> None:
    aggregate = load_script("aggregate")
    monkeypatch.setattr(aggregate, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(aggregate, "REFERENCE_DIR", tmp_path / "reference")
    monkeypatch.setattr(aggregate, "W_MAIN", 3.0)
    identity = [[100 if i == j else 0 for j in range(10)] for i in range(10)]
    cell = {
        "cell_id": make_cell_id("ddpm_unet_pixel", "ancestral", 1000, 3.0, 0), "model": "ddpm_unet_pixel",
        "sampler": "ancestral", "steps": 1000, "w": 3.0, "train_seed": 0, "valid": True,
        "tstr": {"confusion": identity}, "trts": {"confusion": identity},
        "memorization": {"hist": [1] * 64, "tau": 1.3, "mem_rate": 0.01},
    }
    assert "w = 3" in aggregate.make_f4([cell])["caption"]
    assert "w = 3" in aggregate.make_f7([cell])["caption"]
    assert aggregate.MEM_HIST_MAX == default_profile().evaluation.mem_hist_max


def test_measured_evaluation_seconds_is_the_median_of_positive_durations(tmp_path) -> None:
    run_matrix = load_script("run_matrix")
    start = datetime(2026, 9, 14, tzinfo=timezone.utc)
    # 評估秒數 30、50、40、0（Phase 6 那種蓋錯時間的）、−5、60、45：正值的中位數是 45
    for index, seconds in enumerate([30, 50, 40, 0, -5, 60, 45]):
        end = start + timedelta(seconds=seconds + 0.5)
        write_json(tmp_path / f"cell{index}.json", {
            "metadata": {"start_timestamp": start.isoformat(), "end_timestamp": end.isoformat()},
            "generation": {"generation_seconds": 0.5},
        })
    assert run_matrix.measured_evaluation_seconds(tmp_path) == pytest.approx(45.0)
    assert run_matrix.measured_evaluation_seconds(tmp_path, minimum=6) is None
    assert run_matrix.measured_evaluation_seconds(tmp_path / "missing") is None
