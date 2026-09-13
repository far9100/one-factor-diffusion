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


def _tiny_setup(fake_train, epochs: int, grad_clip: float | None = 1.0):
    split = Split(images=fake_train.images[:64], labels=fake_train.labels[:64])
    schedule = NoiseSchedule(ScheduleConfig.for_timesteps(50))
    config = TrainConfig(batch_size=32, epochs=epochs, ema_decay=0.9, grad_clip=grad_clip)

    def model_factory() -> UNet:
        return UNet(UNetConfig(base_channels=8, channel_mults=(1, 2), time_embed_dim=16))

    def loss_fn(net, images, labels, generator):  # noqa: ANN001
        return ddpm_loss(net, images, labels, schedule, generator)

    return split, config, model_factory, loss_fn


def _run(tmp_path, monkeypatch, fake_train, *, epochs: int, resume: bool, grad_clip: float | None = 1.0, **kwargs):
    import genlab.training as training_module

    monkeypatch.setattr(training_module, "CHECKPOINT_DIR", tmp_path)
    split, config, model_factory, loss_fn = _tiny_setup(fake_train, epochs, grad_clip)
    return train(
        model_factory=model_factory,
        model_name="ddpm_unet_pixel",
        train_seed=0,
        split=split,
        loss_fn=loss_fn,
        config=config,
        device="cpu",
        resume=resume,
        **kwargs,
    )


def test_training_is_deterministic_for_the_same_seed(tmp_path, monkeypatch, fake_train) -> None:
    a = _run(tmp_path / "a", monkeypatch, fake_train, epochs=2, resume=False)
    b = _run(tmp_path / "b", monkeypatch, fake_train, epochs=2, resume=False)
    assert a["steps"] == b["steps"]
    assert a["final_loss"] == pytest.approx(b["final_loss"], rel=1e-9)
    assert a["last_epoch_mean_loss"] == pytest.approx(b["last_epoch_mean_loss"], rel=1e-9)


def test_grad_clip_none_skips_clipping(tmp_path, monkeypatch, fake_train) -> None:
    """`grad_clip = None` 時一次都不呼叫 clip_grad_norm_；預設 1.0 時每步呼叫一次（§4.5 的 VAE）。

    直接數呼叫次數而不是比較參數的變化量：Adam 的更新對梯度的尺度幾乎不敏感，
    單看一步的參數變化分不出有沒有裁。
    """
    calls: list[float] = []
    real_clip = torch.nn.utils.clip_grad_norm_

    def spy(parameters, max_norm, *args, **kwargs):  # noqa: ANN001, ANN202
        calls.append(float(max_norm))
        return real_clip(parameters, max_norm, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)
    clipped = _run(tmp_path / "a", monkeypatch, fake_train, epochs=1, resume=False, grad_clip=1.0)
    assert calls == [1.0] * clipped["steps"]

    calls.clear()
    unclipped = _run(tmp_path / "b", monkeypatch, fake_train, epochs=1, resume=False, grad_clip=None)
    assert calls == []
    assert unclipped["steps"] == clipped["steps"]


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


# --------------------------------------------------------------------------------------
# 訓練途中的取樣快照與損失曲線（plan.md §4.5、§4.10 的 V9）
# --------------------------------------------------------------------------------------


def test_snapshot_hook_does_not_change_the_training_trajectory(
    tmp_path, monkeypatch, fake_train
) -> None:
    """加了快照之後，訓練必須走出完全相同的一條軌跡。

    這是 V9 的端到端性質：快照是在訓練途中插進去的一段取樣，若它讓後續每一步的
    雜訊、時間步或標籤丟棄位移，訓練照樣會收斂，只是再也無法從種子重現——
    沒有任何錯誤訊息，只會表現成「同一個種子跑兩次結果不一樣」。

    這條性質目前由兩道機制共同保證：訓練迴圈本身只用顯式的 generator（`data_gen`
    與 `noise_gen`），以及 `run_snapshot` 的全域 RNG 護欄。第一道就足以讓這個測試
    通過，所以它**不是**護欄的測試——護欄另外由
    `test_run_snapshot_restores_the_global_rng_state` 直接驗證。兩者都留著：
    這裡守的是「不論將來怎麼改，快照都不准動到訓練」這個結果。
    """
    careless_calls: list[int] = []

    def careless_snapshot(ema_model, epoch: int) -> None:
        careless_calls.append(epoch)
        # 沒有傳 generator，抽的就是全域 RNG——正是護欄要擋下的那種寫法。
        torch.randn(64, 8)
        torch.manual_seed(epoch * 1000 + 7)

    baseline = _run(tmp_path / "a", monkeypatch, fake_train, epochs=2, resume=False)
    with_snapshots = _run(
        tmp_path / "b", monkeypatch, fake_train, epochs=2, resume=False,
        snapshot_epochs=(1, 2), snapshot_fn=careless_snapshot,
    )

    assert careless_calls == [1, 2], "快照必須在指定的 epoch 被呼叫"
    assert with_snapshots["steps"] == baseline["steps"]
    assert with_snapshots["final_loss"] == pytest.approx(baseline["final_loss"], rel=1e-12)
    assert with_snapshots["last_epoch_mean_loss"] == pytest.approx(
        baseline["last_epoch_mean_loss"], rel=1e-12
    )


def test_snapshot_hook_only_fires_on_the_listed_epochs(tmp_path, monkeypatch, fake_train) -> None:
    seen: list[int] = []
    _run(
        tmp_path, monkeypatch, fake_train, epochs=2, resume=False,
        snapshot_epochs=(2,), snapshot_fn=lambda model, epoch: seen.append(epoch),
    )
    assert seen == [2]


def test_snapshot_hook_receives_ema_weights_and_restores_train_mode(
    tmp_path, monkeypatch, fake_train
) -> None:
    """§4.5 規定取樣一律用 EMA 權重；回呼結束後模型必須回到 train()。"""
    observed: list[bool] = []

    def snapshot(ema_model, epoch: int) -> None:
        # EMA 的 shadow 建構時就是 eval()，這是它與正在訓練的那份權重的區別之一。
        observed.append(ema_model.training)
        ema_model.eval()

    summary = _run(
        tmp_path, monkeypatch, fake_train, epochs=1, resume=False,
        snapshot_epochs=(1,), snapshot_fn=snapshot,
    )
    assert observed == [False], "傳進回呼的必須是 eval 模式的 EMA 權重"
    assert summary["steps"] == 2


def test_summary_carries_the_loss_curve_and_the_snapshot_epochs(
    tmp_path, monkeypatch, fake_train
) -> None:
    summary = _run(
        tmp_path, monkeypatch, fake_train, epochs=2, resume=False,
        loss_curve_stride=2, snapshot_epochs=(1,), snapshot_fn=lambda m, e: None,
    )
    # 4 步、每 2 步一個桶 → 2 個點。
    assert summary["loss_curve_stride"] == 2
    assert len(summary["loss_curve"]) == 2
    assert summary["snapshot_epochs"] == [1]
    # CPU 上沒有顯存可量，欄位存在但是 None。
    assert summary["peak_vram_bytes"] is None


def test_loss_curve_survives_an_interrupted_run(tmp_path, monkeypatch, fake_train) -> None:
    """續跑後的曲線必須與一路跑完相同。

    前半段的逐步損失在續跑時已經不在記憶體裡；只累積當次執行的話曲線會從中間開始，
    而那在圖上看起來像是「這個種子收斂得特別快」，不像是缺陷。
    """
    _run(tmp_path, monkeypatch, fake_train, epochs=1, resume=False, loss_curve_stride=1)
    resumed = _run(tmp_path, monkeypatch, fake_train, epochs=2, resume=True, loss_curve_stride=1)
    straight = _run(
        tmp_path / "straight", monkeypatch, fake_train, epochs=2, resume=False, loss_curve_stride=1
    )
    assert len(resumed["loss_curve"]) == 4
    assert resumed["loss_curve"] == pytest.approx(straight["loss_curve"], rel=1e-9)


def test_run_snapshot_restores_the_global_rng_state() -> None:
    """`run_snapshot` 的契約：回呼再怎麼亂用全域 RNG，出來時狀態必須原封不動。

    目前的訓練迴圈只用顯式的 generator，所以全域 RNG 就算被動到也影響不了訓練。
    護欄仍然留著，因為那件事是**現在**的模型碰巧成立的——U-Net 沒有 dropout、
    用的是 GroupNorm 而不是 BatchNorm。之後接上的 DiT 或任何用到全域 RNG 的損失，
    都會讓那個巧合失效。把性質做成結構性的，就不必每次加模型都重新確認一次。
    """
    from genlab.training import run_snapshot

    model = nn.Linear(4, 3)
    ema_model = nn.Linear(4, 3).eval()

    torch.manual_seed(1234)
    before = torch.get_rng_state()
    expected = torch.randn(5)

    torch.set_rng_state(before)
    run_snapshot(
        lambda m, e: (torch.randn(1000), torch.manual_seed(999)),  # 蓄意破壞全域狀態
        ema_model,
        epoch=1,
        model=model,
    )
    assert torch.equal(torch.get_rng_state(), before), "全域 RNG 狀態沒有被還原"
    assert torch.equal(torch.randn(5), expected), "還原後抽出的值必須與沒呼叫過一樣"
    assert model.training is True, "回呼結束後模型必須回到 train()"


def test_run_snapshot_restores_state_even_when_the_callback_raises() -> None:
    """回呼丟例外時也要還原：否則一次失敗的快照會讓整個訓練從此不可重現。"""
    from genlab.training import run_snapshot

    model = nn.Linear(4, 3).eval()
    # 兩個模型都要在取狀態之前建好：建構本身會抽全域 RNG，
    # 寫在呼叫的引數裡就會在 run_snapshot 進場之前先動掉狀態。
    ema_model = nn.Linear(4, 3)
    torch.manual_seed(7)
    before = torch.get_rng_state()

    def boom(ema_model, epoch: int) -> None:
        torch.randn(100)
        raise RuntimeError("快照失敗")

    with pytest.raises(RuntimeError):
        run_snapshot(boom, ema_model, epoch=1, model=model)
    assert torch.equal(torch.get_rng_state(), before)
    assert model.training is True
