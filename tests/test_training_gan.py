# GAN 訓練迴圈的測試（plan.md §4.5、§5 Phase 8 任務 3）：冒煙、含 dropout 的續跑、探針與快照不動軌跡、standing statistics。
"""續跑是這裡最重要的一條：F0 的 dropout 走全域 RNG，checkpoint 若沒存全域 RNG 的狀態，
續跑就是另一條軌跡，而那在真實訓練裡只像正常的隨機波動。standing statistics 直接對照
「那幾批的經驗均值」——它是 EMA 生成器唯一一處不是「平均權重」也不是「複製 buffer」的東西。
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from genlab.config import gan2014_config, replace, smoke_profile
from genlab.data import Split
from genlab.nn.gan import Generator, MLPGenerator2014
from genlab.training import load_ema_model
from genlab.training_gan import (
    BatchCycler,
    discriminator_input,
    recompute_standing_statistics,
    sample_z,
    train_gan,
)


def _split(fake_train) -> Split:  # noqa: ANN001
    return Split(images=fake_train.images, labels=fake_train.labels)


def _run(tmp_path, monkeypatch, split: Split, config, *, resume: bool, model_name: str = "cgan_sn_pixel", **kwargs):  # noqa: ANN001
    import genlab.training as training_module

    monkeypatch.setattr(training_module, "CHECKPOINT_DIR", tmp_path)
    return train_gan(
        config=config, model_name=model_name, train_seed=0, split=split, device="cpu", resume=resume, **kwargs
    )


# --------------------------------------------------------------------------------------
# 冒煙
# --------------------------------------------------------------------------------------


def test_smoke_training_runs_and_writes_a_loadable_checkpoint(tmp_path, monkeypatch, fake_train) -> None:
    cfg = smoke_profile().gan
    summary = _run(tmp_path, monkeypatch, _split(fake_train), cfg, resume=False)
    assert summary["steps"] == summary["expected_steps"] == cfg.budget_updates
    assert summary["n_dis"] == cfg.n_dis
    assert math.isfinite(summary["final_loss"]) and math.isfinite(summary["final_loss_d"])
    assert len(summary["loss_curve"]) == len(summary["loss_curve_d"]) == 1  # 4 步落在同一個 100 步的桶
    assert summary["fd_curve"] is None  # 沒給探針
    assert summary["standing_stats"]["batches"] == cfg.standing_stats_batches
    assert summary["params_discriminator"] > 0 and summary["final_lr"] == cfg.lr

    payload = torch.load(summary["checkpoint"], map_location="cpu", weights_only=False)
    assert {"model", "ema", "optimizer", "discriminator", "optimizer_d", "standing_stats"} <= set(payload)
    # EMA 與 live 不同（0.999 走了 4 步），而且 `load_ema_model` 對一個新建的 Generator 嚴格載得進去
    differs = any(
        not torch.equal(payload["ema"][k], payload["model"][k])
        for k in payload["ema"] if payload["ema"][k].dtype.is_floating_point and "running" not in k
    )
    assert differs
    loaded = load_ema_model(Generator(cfg), summary["checkpoint"], "cpu")
    assert loaded.training is False
    z = torch.randn(4, cfg.z_dim)
    assert loaded(z, torch.arange(4)).shape == (4, 1, 28, 28)


def test_mlp2014_smoke_training_runs(tmp_path, monkeypatch, fake_train) -> None:
    cfg = smoke_profile().gan2014
    summary = _run(tmp_path, monkeypatch, _split(fake_train), cfg, resume=False, model_name="cgan_mlp2014_pixel")
    assert summary["steps"] == cfg.budget_updates and summary["n_dis"] == 1
    assert summary["standing_stats"] is None  # 沒有 BatchNorm
    assert summary["final_momentum"] == pytest.approx(cfg.momentum_end)
    assert summary["final_lr"] == pytest.approx(cfg.lr * cfg.lr_decay ** (-cfg.budget_updates))
    loaded = load_ema_model(MLPGenerator2014(cfg), summary["checkpoint"], "cpu")
    # EMA 0：ema 就是最終權重
    payload = torch.load(summary["checkpoint"], map_location="cpu", weights_only=False)
    assert all(torch.equal(payload["ema"][k], payload["model"][k]) for k in payload["ema"])
    out = loaded(torch.rand(3, cfg.z_dim) * 2 - 1, torch.arange(3))
    assert out.shape == (3, 1, 28, 28) and bool((out > 0).all()) and bool((out < 1).all())


# --------------------------------------------------------------------------------------
# 續跑
# --------------------------------------------------------------------------------------


class _Interrupt(Exception):
    """模擬第 1 個 epoch 之後被中斷。"""


def test_resume_with_dropout_matches_a_straight_run(tmp_path, monkeypatch, fake_train) -> None:
    """F0 有 dropout（全域 RNG）：續跑後的 G／D 損失必須與一路跑完相同，全域 RNG 狀態有存有還。

    中斷用快照回呼丟例外來模擬（快照在該 epoch 的 checkpoint 寫完之後才跑），而不是改 `epochs`：
    F0 的動量排程依總步數內插，改了總步數就不是同一條軌跡。
    """
    cfg = replace(smoke_profile().gan2014, epochs=2, budget_updates=4)
    split = _split(fake_train)

    def interrupt(ema_model, epoch: int) -> None:  # noqa: ANN001
        raise _Interrupt

    with pytest.raises(_Interrupt):
        _run(tmp_path / "a", monkeypatch, split, cfg, resume=False, model_name="cgan_mlp2014_pixel",
             snapshot_epochs=(1,), snapshot_fn=interrupt)
    assert (tmp_path / "a" / "cgan_mlp2014_pixel_s0_last.pt").exists()
    resumed = _run(tmp_path / "a", monkeypatch, split, cfg, resume=True, model_name="cgan_mlp2014_pixel")
    straight = _run(tmp_path / "b", monkeypatch, split, cfg, resume=False, model_name="cgan_mlp2014_pixel")
    assert resumed["steps"] == straight["steps"] == 4 and resumed["epochs"] == 2
    assert resumed["final_loss"] == pytest.approx(straight["final_loss"], rel=1e-5)
    assert resumed["final_loss_d"] == pytest.approx(straight["final_loss_d"], rel=1e-5)
    assert resumed["data_passes"] == straight["data_passes"]


def test_training_is_deterministic_for_the_same_seed(tmp_path, monkeypatch, fake_train) -> None:
    cfg = smoke_profile().gan
    a = _run(tmp_path / "a", monkeypatch, _split(fake_train), cfg, resume=False)
    b = _run(tmp_path / "b", monkeypatch, _split(fake_train), cfg, resume=False)
    assert a["final_loss"] == pytest.approx(b["final_loss"], rel=1e-9)
    assert a["final_loss_d"] == pytest.approx(b["final_loss_d"], rel=1e-9)


# --------------------------------------------------------------------------------------
# 探針與快照不改變軌跡
# --------------------------------------------------------------------------------------


def test_probe_and_snapshot_do_not_change_the_trajectory(tmp_path, monkeypatch, fake_train) -> None:
    cfg = replace(smoke_profile().gan, epochs=2, budget_updates=4)
    split = _split(fake_train)
    baseline = _run(tmp_path / "a", monkeypatch, split, cfg, resume=False)

    probe_calls: list[bool] = []

    def careless_probe(ema_model) -> float:  # noqa: ANN001
        probe_calls.append(ema_model.training)
        torch.randn(16)  # 沒有 generator：抽的就是全域 RNG，正是護欄要擋的寫法
        torch.manual_seed(123)
        return 1.0

    def careless_snapshot(ema_model, epoch: int) -> None:  # noqa: ANN001
        torch.rand(8)
        torch.manual_seed(epoch)

    with_hooks = _run(
        tmp_path / "b", monkeypatch, split, cfg, resume=False,
        probe=careless_probe, snapshot_epochs=(1, 2), snapshot_fn=careless_snapshot,
    )
    assert with_hooks["final_loss"] == pytest.approx(baseline["final_loss"], rel=1e-9)
    assert with_hooks["final_loss_d"] == pytest.approx(baseline["final_loss_d"], rel=1e-9)
    assert with_hooks["fd_curve"] == [1.0, 1.0] and len(probe_calls) == 2
    assert all(flag is False for flag in probe_calls)  # 探針拿到的是 eval 模式的 EMA 生成器


# --------------------------------------------------------------------------------------
# standing statistics
# --------------------------------------------------------------------------------------


def test_standing_statistics_are_the_batch_averages_of_those_batches() -> None:
    torch.manual_seed(0)
    cfg = replace(smoke_profile().gan, standing_stats_batches=3, batch_size=40)
    generator = Generator(cfg)
    norms = [m for m in generator.modules() if isinstance(m, nn.BatchNorm2d)]
    # 先讓 running stats 偏離初始值：跑幾批訓練模式的前向
    generator.train()
    for _ in range(3):
        generator(torch.randn(16, cfg.z_dim), torch.arange(16) % 10)
    before = [bn.running_mean.clone() for bn in norms]

    record = recompute_standing_statistics(generator, cfg, model_name="cgan_sn_pixel", train_seed=0, device="cpu")
    assert record == {**record, "batches": 3, "batch_size": 40, "batchnorm_layers": len(norms)}
    assert generator.training is False and all(bn.momentum == 0.1 for bn in norms)
    assert all(torch.isfinite(bn.running_mean).all() and torch.isfinite(bn.running_var).all() for bn in norms)
    assert any(not torch.allclose(a, bn.running_mean) for a, bn in zip(before, norms))

    # 對照：同一個種子再跑一次，用 hook 收下第一個 BN 的輸入，逐批均值的平均要等於 running_mean
    after = [bn.running_mean.clone() for bn in norms]
    seen: list[torch.Tensor] = []
    handle = norms[0].register_forward_hook(lambda module, inputs, output: seen.append(inputs[0].detach().clone()))
    recompute_standing_statistics(generator, cfg, model_name="cgan_sn_pixel", train_seed=0, device="cpu")
    handle.remove()
    assert len(seen) == 3
    empirical = torch.stack([x.mean(dim=(0, 2, 3)) for x in seen]).mean(dim=0)
    assert torch.allclose(norms[0].running_mean, empirical, atol=1e-5)
    assert all(torch.allclose(a, bn.running_mean) for a, bn in zip(after, norms))  # 同種子可重現


def test_standing_statistics_skip_when_disabled_or_without_batchnorm() -> None:
    cfg = replace(smoke_profile().gan, standing_stats_batches=0)
    assert recompute_standing_statistics(Generator(cfg), cfg, model_name="m", train_seed=0, device="cpu") is None
    cfg2014 = smoke_profile().gan2014
    assert recompute_standing_statistics(MLPGenerator2014(cfg2014), cfg2014, model_name="m", train_seed=0, device="cpu") is None


# --------------------------------------------------------------------------------------
# 資料游標與 D 的輸入值域
# --------------------------------------------------------------------------------------


def test_batch_cycler_repermutes_drops_the_tail_and_resumes() -> None:
    images = torch.arange(10, dtype=torch.float32).view(10, 1, 1, 1).expand(10, 1, 28, 28).clone()
    split = Split(images=images, labels=torch.arange(10))
    cycler = BatchCycler(split, 4, torch.Generator().manual_seed(0))
    seen_first_pass = torch.cat([cycler.next()[1] for _ in range(2)])
    assert len(set(seen_first_pass.tolist())) == 8  # 一輪內不重複
    assert cycler.passes == 1
    cycler.next()  # 第 3 批：10 個裡只剩 2 個，不足一批，重新排列
    assert cycler.passes == 2 and cycler.cursor == 4

    # 狀態來回：另一個游標載入後接著吐出相同的批次
    other = BatchCycler(split, 4, torch.Generator().manual_seed(0))
    other.generator.set_state(cycler.generator.get_state())
    other.load_state_dict(cycler.state_dict())
    for _ in range(5):
        assert torch.equal(cycler.next()[1], other.next()[1])


def test_discriminator_input_range_follows_the_generator() -> None:
    images = torch.tensor([-1.0, 0.0, 1.0]).view(3, 1, 1, 1).expand(3, 1, 28, 28)
    assert torch.equal(discriminator_input(images, Generator(smoke_profile().gan)), images)
    unit = discriminator_input(images, MLPGenerator2014(smoke_profile().gan2014))
    assert torch.allclose(unit[:, 0, 0, 0], torch.tensor([0.0, 0.5, 1.0]))
    cfg = gan2014_config()
    z = sample_z(5, cfg, torch.Generator().manual_seed(0), "cpu")
    assert z.shape == (5, 100) and bool((z.abs() <= 1).all())
