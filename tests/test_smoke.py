# 端到端冒煙測試：訓練 → 生成 → 評估，全程用 smoke profile 跑在暫存目錄（plan.md §2.5）。
"""單元測試各自檢查一個零件，這裡檢查它們接得起來。

實務上最常見的失敗不是某個函式算錯，而是介面對不上：取樣器要的 shape 和
生成器給的不一樣、生成集合存成 uint8 但讀回來忘了轉、checkpoint 存了原始權重
但評估要的是 EMA。這些在單元測試裡都看不出來，因為每個零件單獨看都是對的。

smoke profile 的每一項都不是隨意縮小的（見 `config.smoke_profile` 的說明）：
T = 50 但 β 端點依 §4.3 縮放，EMA 用 0.9 而非 0.999，judge 的 ≥99% 門檻關閉。
少了任何一項，這個測試就會在測一個沒有意義的設定。
"""

from __future__ import annotations

import pytest
import torch

from genlab.config import smoke_profile
from genlab.data import Split, from_uint8
from genlab.diffusion.ddim import ddim_sample
from genlab.diffusion.ddpm import ancestral_sample, ddpm_loss
from genlab.diffusion.schedule import NoiseSchedule
from genlab.eval.classifier_metrics import evaluate_classifier, train_classifier
from genlab.eval.efficiency import efficiency_report, forward_gflops, parameter_count
from genlab.eval.report import CELL_KEYS, evaluate_generated_set
from genlab.generate import generate_set, load_generated, save_generated
from genlab.matrix import Cell
from genlab.nn.classifier import accuracy, predict
from genlab.nn.unet import UNet
from genlab.training import load_ema_model, train
from genlab.utils import metadata_block, utc_timestamp


pytestmark = pytest.mark.smoke


def test_end_to_end_train_generate_evaluate(tmp_path, monkeypatch, fake_train, fake_test) -> None:
    """訓練 → 生成 → judge 打分，全部走正式路徑，只是規模縮小。"""
    import genlab.training as training_module

    monkeypatch.setattr(training_module, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    profile = smoke_profile()
    device = "cpu"

    schedule = NoiseSchedule(profile.schedule, device=device)
    # 冒煙用的排程仍必須真的走到雜訊，否則排程索引寫錯也會通過。
    assert float(schedule.sqrt_alphas_cumprod[-1]) < 0.01

    split = Split(images=fake_train.images, labels=fake_train.labels)
    null_index = profile.unet.num_classes

    def model_factory() -> UNet:
        return UNet(profile.unet)

    def loss_fn(net, images, labels, generator):  # noqa: ANN001
        mask = torch.rand(labels.shape, device=labels.device, generator=generator) < profile.train.p_uncond
        dropped = torch.where(mask, torch.full_like(labels, null_index), labels)
        return ddpm_loss(net, images, dropped, schedule, generator)

    # --- 訓練 ---
    summary = train(
        model_factory=model_factory,
        model_name="smoke_ddpm_unet_pixel",
        train_seed=0,
        split=split,
        loss_fn=loss_fn,
        config=profile.train,
        device=device,
    )
    assert summary["steps"] == summary["expected_steps"] > 0
    assert summary["final_loss"] is not None and summary["final_loss"] == summary["final_loss"]

    # --- 取樣一定要用 EMA 權重（§4.5）---
    model = load_ema_model(UNet(profile.unet), summary["checkpoint"], device)
    assert model.training is False

    cell = Cell("ddpm_unet_pixel", "ancestral", profile.evaluation.ancestral_steps, profile.evaluation.w_main, 0)

    def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
        return ancestral_sample(
            model, schedule, shape, labels, w=w, generator=generator, device=device
        )

    images, labels, generation = generate_set(
        sampler,
        sample_shape=(profile.unet.in_channels, 28, 28),
        n_per_class=profile.evaluation.images_per_class,
        batch_size=profile.evaluation.generation_batch,
        gen_seed=cell.gen_seed,
        w=cell.w,
        device=device,
    )
    assert images.shape == (10 * profile.evaluation.images_per_class, 1, 28, 28)
    assert images.dtype == torch.uint8
    assert torch.isfinite(images.float()).all(), "生成集合含 NaN，表示取樣過程發散"
    assert generation["generation_seconds"] >= 0.0
    # 量化前的截斷統計會一路走進 cell JSON（plan.md §4.8）。
    assert generation["nonfinite_count"] == 0
    assert 0.0 <= generation["clip_fraction"] <= 1.0

    # --- 儲存與讀回 ---
    save_generated(
        cell.cell_id, images, labels,
        metadata=metadata_block(
            start_timestamp=utc_timestamp(), config=profile,
            seeds={"train": 0, "gen": cell.gen_seed, "tstr": cell.tstr_seed},
            checkpoint=summary["checkpoint"],
        ),
        generation=generation,
        root=tmp_path / "generated",
    )
    reloaded = load_generated(cell.cell_id, root=tmp_path / "generated")
    assert len(reloaded) == images.shape[0]
    assert torch.equal(reloaded.labels, labels)

    # --- judge 與 TRTS 形狀的檢查 ---
    judge, _ = train_classifier(
        Split(images=fake_train.images, labels=fake_train.labels),
        epochs=profile.judge.epochs, lr=profile.judge.lr, batch_size=profile.judge.batch_size,
        seed=profile.judge.seed, device=device, cosine_decay=profile.judge.cosine_decay,
        config=profile.classifier,
    )
    # smoke 的 judge 只跑 2 個 epoch，達不到 §4.5 的 99%，所以門檻必須是關的。
    assert profile.judge.enforce_min_accuracy is False

    trts = accuracy(predict(judge, reloaded.images), reloaded.labels)
    assert 0.0 <= trts <= 1.0

    tstr_model, _ = train_classifier(
        reloaded, epochs=profile.evaluation.tstr_epochs, lr=profile.evaluation.tstr_lr,
        batch_size=profile.evaluation.tstr_batch_size, seed=cell.tstr_seed, device=device,
        config=profile.classifier,
    )
    tstr = evaluate_classifier(tstr_model, Split(images=fake_test.images, labels=fake_test.labels))
    assert 0.0 <= tstr["accuracy"] <= 1.0
    assert len(tstr["per_class"]) == 10

    # --- DDIM 取樣與完整評估（§4.7）---
    # 用 DDIM 另外生成一批：軸向 A 走的是同一組權重、不同的取樣器，
    # 而 §4.7 的四個指標對兩者一視同仁，所以整條鏈必須在這裡就跑通。
    ddim_cell = Cell("ddpm_unet_pixel", "ddim", profile.evaluation.step_grid[0], profile.evaluation.w_main, 0)

    def ddim_sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
        return ddim_sample(
            model, schedule, shape, labels,
            steps=ddim_cell.steps, w=w, generator=generator, device=device,
        )

    ddim_images, ddim_labels, ddim_generation = generate_set(
        ddim_sampler,
        sample_shape=(profile.unet.in_channels, 28, 28),
        n_per_class=profile.evaluation.images_per_class,
        batch_size=profile.evaluation.generation_batch,
        gen_seed=ddim_cell.gen_seed,
        w=ddim_cell.w,
        device=device,
    )
    assert ddim_images.shape == images.shape
    # 步數少了兩個數量級，生成時間必須跟著掉——這是軸向 A 存在的理由。
    assert ddim_generation["generation_seconds"] < generation["generation_seconds"]

    ddim_set = Split(images=from_uint8(ddim_images), labels=ddim_labels)
    efficiency = efficiency_report(
        params=parameter_count(model),
        gflops_forward=forward_gflops(model, (profile.unet.in_channels, 28, 28)),
        nfe=ddim_cell.nfe,
        train_seconds=summary["total_seconds"],
        gen_seconds=ddim_generation["generation_seconds"],
        gen_seconds_per_image=ddim_generation["generation_seconds_per_image"],
    )

    report = evaluate_generated_set(
        ddim_cell,
        ddim_set,
        generation=ddim_generation,
        judge=judge,
        real_train=Split(images=fake_train.images, labels=fake_train.labels),
        real_test=Split(images=fake_test.images, labels=fake_test.labels),
        profile=profile,
        efficiency=efficiency,
        metadata=metadata_block(start_timestamp=utc_timestamp(), config=profile),
    )

    # §4.8 的 schema 是一份契約：少一個鍵就代表某個軸向之後會漏掉一段結果。
    assert set(report) == set(CELL_KEYS)
    assert report["valid"] is True
    assert report["cell_id"] == ddim_cell.cell_id and report["axis"] == "A"

    # smoke 只有 100 張生成影像，在 256 維的特徵空間裡最多張出 99 維——
    # 這正是 §4.7 第 3 項要求把特徵值夾到 0 的情境，沒夾就會得到 NaN。
    fd = report["features"]["fd"]
    assert fd == fd and fd >= 0.0, "FD 是 NaN 或負值，代表秩虧的共變異沒有被處理"

    prdc = report["features"]["prdc"]
    assert prdc["k"] == profile.evaluation.prdc_k
    assert len(prdc["per_class"]["density"]) == 10
    for name in ("precision", "recall", "density", "coverage"):
        assert 0.0 <= prdc[name] <= (1.0 + 1.0 / profile.evaluation.prdc_k) + 1e-9

    memorization = report["memorization"]
    assert sum(memorization["hist"]) == len(ddim_set)
    assert 0.0 <= memorization["mem_rate"] <= 1.0
    # w_main 且 seed 0 的格位要記下最近的 16 對，供 V12 使用（§4.7 第 4 項）。
    assert len(memorization["nearest"]) == 16

    assert 0.0 <= report["tstr"]["accuracy"] <= 1.0
    assert len(report["trts"]["confusion"]) == 10
    assert report["efficiency"]["nfe"] == ddim_cell.nfe
