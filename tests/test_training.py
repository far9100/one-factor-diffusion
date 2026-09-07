# 訓練迴圈的測試：EMA 的更新公式、決定性、以及中斷後續跑。
"""續跑正確性是這裡最重要的一條。

§2.4 第 3 條要求長時間執行可續跑，而矩陣要跑數十個 GPU 小時，中途被打斷幾乎必然。
如果續跑後走的是另一條軌跡（例如 generator 狀態沒還原、資料順序從頭來過），
那麼「中斷過的那個 seed」與「沒中斷的那兩個」就不是同一個實驗，
而 mean ± std 會把這個差異當成模型的變異吞下去。
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from genlab.config import ScheduleConfig, TrainConfig, UNetConfig
from genlab.data import Split
from genlab.diffusion.ddpm import ddpm_loss
from genlab.diffusion.schedule import NoiseSchedule
from genlab.nn.unet import UNet
from genlab.training import EMA, checkpoint_paths, data_generator_seed, load_ema_model, noise_generator_seed, train


# --------------------------------------------------------------------------------------
# EMA
# --------------------------------------------------------------------------------------


def test_ema_update_matches_the_formula() -> None:
    torch.manual_seed(0)
    model = nn.Linear(4, 3)
    ema = EMA(model, decay=0.9)

    old = [p.detach().clone() for p in ema.shadow.parameters()]
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p))
    new = [p.detach().clone() for p in model.parameters()]

    ema.update(model)

    for shadow, o, n in zip(ema.shadow.parameters(), old, new):
        assert torch.allclose(shadow, 0.9 * o + 0.1 * n, atol=1e-6)


def test_ema_starts_as_a_copy_and_does_not_track_gradients() -> None:
    model = nn.Linear(4, 3)
    ema = EMA(model, decay=0.999)
    for shadow, param in zip(ema.shadow.parameters(), model.parameters()):
        assert torch.equal(shadow, param)
        assert shadow.requires_grad is False


def test_ema_at_the_smoke_decay_actually_moves() -> None:
    """0.999 搭配 4 步只會移動 0.4%，這正是 smoke 必須用 0.9 的原因。"""
    assert 0.999**4 > 0.99
    assert 0.9**4 < 0.7


# --------------------------------------------------------------------------------------
# 種子
# --------------------------------------------------------------------------------------


def test_data_and_noise_generators_have_distinct_seeds() -> None:
    # 兩者分開，是為了讓「換一個資料順序」不會連帶改變抽到的雜訊。
    assert data_generator_seed("ddpm_unet_pixel", 0) != noise_generator_seed("ddpm_unet_pixel", 0)
    assert data_generator_seed("ddpm_unet_pixel", 0) != data_generator_seed("ddpm_unet_pixel", 1)
    assert data_generator_seed("ddpm_unet_pixel", 0) != data_generator_seed("fm_unet_pixel", 0)


def test_checkpoint_paths_follow_section_3_3() -> None:
    last, final = checkpoint_paths("ddpm_unet_pixel", 0)
    assert last.name == "ddpm_unet_pixel_s0_last.pt"
    assert final.name == "ddpm_unet_pixel_s0.pt"


# --------------------------------------------------------------------------------------
# 訓練迴圈
# --------------------------------------------------------------------------------------


def _tiny_setup(fake_train, epochs: int):
    split = Split(images=fake_train.images[:64], labels=fake_train.labels[:64])
    schedule = NoiseSchedule(ScheduleConfig.for_timesteps(50))
    config = TrainConfig(batch_size=32, epochs=epochs, ema_decay=0.9)

    def model_factory() -> UNet:
        return UNet(UNetConfig(base_channels=8, channel_mults=(1, 2), time_embed_dim=16))

    def loss_fn(net, images, labels, generator):  # noqa: ANN001
        return ddpm_loss(net, images, labels, schedule, generator)

    return split, config, model_factory, loss_fn


def _run(tmp_path, monkeypatch, fake_train, *, epochs: int, resume: bool):
    import genlab.training as training_module

    monkeypatch.setattr(training_module, "CHECKPOINT_DIR", tmp_path)
    split, config, model_factory, loss_fn = _tiny_setup(fake_train, epochs)
    return train(
        model_factory=model_factory,
        model_name="ddpm_unet_pixel",
        train_seed=0,
        split=split,
        loss_fn=loss_fn,
        config=config,
        device="cpu",
        resume=resume,
    )


def test_training_is_deterministic_for_the_same_seed(tmp_path, monkeypatch, fake_train) -> None:
    a = _run(tmp_path / "a", monkeypatch, fake_train, epochs=2, resume=False)
    b = _run(tmp_path / "b", monkeypatch, fake_train, epochs=2, resume=False)
    assert a["steps"] == b["steps"]
    assert a["final_loss"] == pytest.approx(b["final_loss"], rel=1e-9)
    assert a["last_epoch_mean_loss"] == pytest.approx(b["last_epoch_mean_loss"], rel=1e-9)


def test_step_count_matches_the_budget(tmp_path, monkeypatch, fake_train) -> None:
    summary = _run(tmp_path, monkeypatch, fake_train, epochs=2, resume=False)
    assert summary["steps_per_epoch"] == 2  # 64 張 / batch 32
    assert summary["steps"] == 4
    assert summary["steps"] == summary["expected_steps"]


def test_interrupted_training_resumes_to_the_same_step_count(tmp_path, monkeypatch, fake_train) -> None:
    """先只跑一個 epoch，再以 resume 跑滿兩個，步數與一路跑完相同。"""
    first = _run(tmp_path, monkeypatch, fake_train, epochs=1, resume=False)
    assert first["steps"] == 2

    resumed = _run(tmp_path, monkeypatch, fake_train, epochs=2, resume=True)
    assert resumed["steps"] == 4
    assert resumed["epochs"] == 2

    straight = _run(tmp_path / "straight", monkeypatch, fake_train, epochs=2, resume=False)
    assert resumed["steps"] == straight["steps"]


def test_resume_restores_generator_state_so_the_trajectory_matches(tmp_path, monkeypatch, fake_train) -> None:
    """續跑後的最終損失必須與一路跑完相同。

    generator 狀態若沒還原，第二個 epoch 會重抽一組不同的時間步與雜訊，
    損失會不一樣——而那個差異在真實訓練裡看起來只像是正常的隨機波動。
    """
    _run(tmp_path, monkeypatch, fake_train, epochs=1, resume=False)
    resumed = _run(tmp_path, monkeypatch, fake_train, epochs=2, resume=True)
    straight = _run(tmp_path / "straight", monkeypatch, fake_train, epochs=2, resume=False)
    assert resumed["final_loss"] == pytest.approx(straight["final_loss"], rel=1e-5)


def test_final_checkpoint_holds_ema_weights_and_is_loadable(tmp_path, monkeypatch, fake_train) -> None:
    summary = _run(tmp_path, monkeypatch, fake_train, epochs=1, resume=False)
    payload = torch.load(summary["checkpoint"], map_location="cpu", weights_only=False)
    assert set(payload) >= {"model", "ema", "optimizer", "step", "epoch", "train_seed"}

    fresh = UNet(UNetConfig(base_channels=8, channel_mults=(1, 2), time_embed_dim=16))
    loaded = load_ema_model(fresh, summary["checkpoint"], "cpu")
    assert loaded.training is False
    for name, tensor in loaded.state_dict().items():
        assert torch.equal(tensor, payload["ema"][name])


def test_ema_weights_differ_from_raw_weights_after_training(tmp_path, monkeypatch, fake_train) -> None:
    summary = _run(tmp_path, monkeypatch, fake_train, epochs=2, resume=False)
    payload = torch.load(summary["checkpoint"], map_location="cpu", weights_only=False)
    differs = any(
        not torch.equal(payload["ema"][k], payload["model"][k])
        for k in payload["ema"]
        if payload["ema"][k].dtype.is_floating_point
    )
    assert differs, "EMA 權重與原始權重完全相同，代表 EMA 沒有真的在更新"
