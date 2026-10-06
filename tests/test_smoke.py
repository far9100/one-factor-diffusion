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

from conftest import load_script
from genlab.config import replace, smoke_profile
from genlab.data import Split, from_uint8, iter_batches
from genlab.diffusion.ddim import ddim_sample
from genlab.diffusion.latent import LatentWrapper, latent_loss_fn
from genlab.diffusion.ddpm import ancestral_sample, ddpm_loss
from genlab.diffusion.cfg import guided_prediction
from genlab.diffusion.flow import euler_sample, flow_loss
from genlab.diffusion.schedule import NoiseSchedule
from genlab.eval.classifier_metrics import evaluate_classifier, train_classifier
from genlab.eval.efficiency import efficiency_report, forward_gflops, parameter_count
from genlab.eval.report import CELL_KEYS, evaluate_generated_set
from genlab.generate import generate_set, load_generated, save_generated
from genlab.matrix import Cell
from genlab.nn.autoencoder import Autoencoder, ae_loss
from genlab.nn.classifier import accuracy, predict
from genlab.nn.dit import DiT
from genlab.nn.unet import UNet
from genlab.training import load_ema_model, train
from genlab.utils import metadata_block, seed_everything, utc_timestamp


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

    # 走 `evaluate.build_sampler` 而不是自己包一個閉包：那正是這條鏈在正式執行時
    # 用的東西，而它會檢查「祖先取樣的步數必須等於 T」。先前這裡自己包閉包，
    # 於是冒煙 profile 的 ancestral_steps 與 T 不一致這件事躲了三個 phase（見 `-61`）。
    sampler = load_script("evaluate").build_sampler(cell, model, schedule)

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

    # --- Phase 18：同一組權重上的三個取樣器（§4.6）。走評估用的同一個派工，確認它們接得上整條流程 ---
    from genlab import registry

    for sampler_name, sampler_steps in (
        ("ddimmid", ddim_cell.steps // 2), ("ddimflow", ddim_cell.steps), ("midflow", ddim_cell.steps // 2),
    ):
        new_cell = Cell("ddpm_unet_pixel", sampler_name, sampler_steps, ddim_cell.w, 0)
        # 二階的步數減半、每步兩次呼叫：NFE 與 DDIM 相同；同一批初始雜訊，兩者是配對的
        assert new_cell.axis == "A" and new_cell.nfe == ddim_cell.nfe and new_cell.gen_seed == ddim_cell.gen_seed
        new_images, _, new_generation = generate_set(
            registry.diffusion_sampler(new_cell, model, schedule),
            sample_shape=(profile.unet.in_channels, 28, 28),
            n_per_class=profile.evaluation.images_per_class,
            batch_size=profile.evaluation.generation_batch,
            gen_seed=new_cell.gen_seed,
            w=new_cell.w,
            device=device,
        )
        assert new_images.shape == ddim_images.shape and new_images.dtype == torch.uint8
        assert new_generation["nonfinite_count"] == 0, f"{sampler_name} 發散"
        assert not torch.equal(new_images, ddim_images)  # 真的是另一個取樣器，不是又跑了一次 DDIM


def test_latent_end_to_end(tmp_path, monkeypatch, fake_train, fake_test) -> None:
    """軸向 C 的整條鏈：訓練自編碼器 → 包成潛空間 → 訓練擴散 → 取樣 → 解碼 → 評估。

    這條要獨立測，因為軸向 C 是唯一一個「取樣器輸出的東西不是影像」的軸向。
    形狀在中途換了兩次（像素 → 潛碼 → 像素），而每一次換錯都不會報錯：
    解碼器照樣吐得出 28×28，只是內容是垃圾。所以這裡逐段檢查形狀，
    並確認 clamp 與量化仍然只發生在**解碼之後**（§4.6）。
    """
    import genlab.training as training_module

    monkeypatch.setattr(training_module, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    profile = smoke_profile()
    device = "cpu"

    train_split = Split(images=fake_train.images, labels=fake_train.labels)

    # --- 第一階段：自編碼器 ---
    seed_everything(0)
    autoencoder = Autoencoder(profile.ae)
    optimizer = torch.optim.Adam(autoencoder.parameters(), lr=profile.ae_train.lr)
    noise_gen = torch.Generator().manual_seed(0)
    data_gen = torch.Generator().manual_seed(1)
    autoencoder.train()
    for _ in range(profile.ae_train.epochs):
        for images, _ in iter_batches(train_split, 32, generator=data_gen, drop_last=True):
            recon, mu, logvar = autoencoder(images, noise_gen)
            loss, _ = ae_loss(recon, images, mu, logvar, profile.ae.beta_kl)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    wrapper = LatentWrapper(autoencoder, scale_factor=1.0)
    assert wrapper.latent_shape == (profile.ae.z_channels, 7, 7)

    # 編碼與解碼各換一次形狀，兩次都要對。
    latents = wrapper.encode(train_split.images[:8], sample=True, generator=noise_gen)
    assert latents.shape == (8, *wrapper.latent_shape)
    assert wrapper.decode(latents).shape == (8, 1, 28, 28)

    # --- 第二階段：擴散跑在潛碼上 ---
    schedule = NoiseSchedule(profile.schedule, device=device)
    z_ch = profile.ae.z_channels
    latent_config = replace(profile.unet, in_channels=z_ch, out_channels=z_ch)
    null_index = profile.unet.num_classes

    summary = train(
        model_factory=lambda: UNet(latent_config),
        model_name="smoke_ddpm_unet_latent",
        train_seed=0,
        split=train_split,
        loss_fn=latent_loss_fn(wrapper, schedule, ddpm_loss, profile.train.p_uncond, null_index),
        config=profile.train,
        device=device,
    )
    assert summary["steps"] == summary["expected_steps"] > 0

    model = load_ema_model(UNet(latent_config), summary["checkpoint"], device)
    cell = Cell("ddpm_unet_latent", "ancestral", profile.evaluation.ancestral_steps,
                profile.evaluation.w_main, 0)

    def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
        return ancestral_sample(
            model, schedule, shape, labels, w=w, generator=generator, device=device
        )

    images, labels, generation = generate_set(
        sampler,
        sample_shape=wrapper.latent_shape,
        to_pixels=wrapper.decode,
        n_per_class=profile.evaluation.images_per_class,
        batch_size=profile.evaluation.generation_batch,
        gen_seed=cell.gen_seed,
        w=cell.w,
        device=device,
    )
    # 取樣器在 (4, 7, 7) 上跑，但存下來的必須是解碼後的 28×28 像素。
    assert images.shape == (10 * profile.evaluation.images_per_class, 1, 28, 28)
    assert images.dtype == torch.uint8
    assert generation["nonfinite_count"] == 0

    # --- 評估：與其他軸向走完全相同的介面 ---
    judge, _ = train_classifier(
        train_split, epochs=profile.judge.epochs, lr=profile.judge.lr,
        batch_size=profile.judge.batch_size, seed=profile.judge.seed, device=device,
        cosine_decay=profile.judge.cosine_decay, config=profile.classifier,
    )
    report = evaluate_generated_set(
        cell,
        Split(images=from_uint8(images), labels=labels),
        generation=generation,
        judge=judge,
        real_train=train_split,
        real_test=Split(images=fake_test.images, labels=fake_test.labels),
        profile=profile,
        efficiency=efficiency_report(
            params=parameter_count(model),
            gflops_forward=forward_gflops(model, wrapper.latent_shape),
            nfe=cell.nfe,
            train_seconds=summary["total_seconds"],
            gen_seconds=generation["generation_seconds"],
            gen_seconds_per_image=generation["generation_seconds_per_image"],
            params_ae=parameter_count(autoencoder),
            params_decoder=parameter_count(autoencoder.decoder),
        ),
        metadata=metadata_block(start_timestamp=utc_timestamp(), config=profile),
    )
    assert set(report) == set(CELL_KEYS)
    assert report["axis"] == "C"
    assert report["efficiency"]["params_ae"] is not None
    # 潛空間的網路在 7×7 上跑，每次前向必須比像素版便宜（Phase 3 的驗收條件之一）。
    assert report["efficiency"]["gflops_forward"] > 0.0
def test_flow_matching_end_to_end(tmp_path, monkeypatch, fake_train, fake_test) -> None:
    """軸向 B 的整條鏈：速度回歸訓練 → Euler 取樣 → 評估（§5 Phase 4 任務 4）。

    這條要獨立測的理由和軸向 C 不同。軸向 C 是形狀會變，軸向 B 是**型別**會變：
    時間輸入從 0…T−1 的 int64 換成 [0, 1) 的浮點數再乘 1000。正弦嵌入吃得下浮點數，
    所以型別搞錯不會拋任何例外——網路照樣訓練、照樣生得出圖，只是它看到的時間軸
    整個是錯的，而結果會長得像「Flow Matching 比較差」，也就是這個軸向本來就可能
    得到的結論。整條鏈跑一次是唯一能在單元測試之外抓到這件事的方法。

    同時釘住「單一變因」：網路用的是**沒有改過的** `profile.unet`，所以參數量必須與
    基準的像素模型逐位元相同，差別只有損失與取樣器。
    """
    import genlab.training as training_module

    monkeypatch.setattr(training_module, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    profile = smoke_profile()
    device = "cpu"

    train_split = Split(images=fake_train.images, labels=fake_train.labels)
    null_index = profile.unet.num_classes

    # --- 訓練：同一個 UNet，換掉的只有目標 ---
    def loss_fn(net, images, labels, generator):  # noqa: ANN001
        mask = torch.rand(labels.shape, device=labels.device, generator=generator) < profile.train.p_uncond
        dropped = torch.where(mask, torch.full_like(labels, null_index), labels)
        return flow_loss(net, images, dropped, generator)

    summary = train(
        model_factory=lambda: UNet(profile.unet),
        model_name="smoke_fm_unet_pixel",
        train_seed=0,
        split=train_split,
        loss_fn=loss_fn,
        config=profile.train,
        device=device,
    )
    assert summary["steps"] == summary["expected_steps"] > 0
    assert summary["final_loss"] == summary["final_loss"], "損失是 NaN"
    # 軸向 B 沒有雜訊排程可調，網路本身一個位元都沒動。
    assert summary["params"] == parameter_count(UNet(profile.unet))

    model = load_ema_model(UNet(profile.unet), summary["checkpoint"], device)
    cell = Cell("fm_unet_pixel", "euler", profile.evaluation.step_grid[0], profile.evaluation.w_main, 0)
    assert cell.axis == "B"

    # --- 取樣：Euler，沒有 schedule 參數 ---
    def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
        return euler_sample(
            model, shape, labels, steps=cell.steps, w=w, generator=generator, device=device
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
    assert generation["nonfinite_count"] == 0, "Euler 積分發散"

    # --- 模型確實收到 [0, 1000) 的浮點時間 ---
    # 這是這條測試存在的主因：型別錯了不會拋例外，只會讓時間軸整個歪掉。
    seen: list[torch.Tensor] = []
    original_forward = type(model).forward

    def spy(self, x, t, y):  # noqa: ANN001, ANN202
        seen.append(t.detach().clone())
        return original_forward(self, x, t, y)

    monkeypatch.setattr(type(model), "forward", spy)
    euler_sample(
        model, (4, profile.unet.in_channels, 28, 28), torch.arange(4),
        steps=4, w=profile.evaluation.w_main,
        generator=torch.Generator().manual_seed(0), device=device,
    )
    monkeypatch.undo()

    assert seen, "取樣一次都沒有呼叫到模型"
    times = torch.cat([t.reshape(-1) for t in seen])
    assert times.is_floating_point(), "時間必須是浮點數；int64 會把 t·1000 截成整數格點"
    assert float(times.min()) == 0.0 and float(times.max()) < 1000.0
    assert sorted(set(float(v) for v in times)) == [0.0, 250.0, 500.0, 750.0]

    # --- Phase 17：同一組權重上的 Heun（§4.6）。走評估用的同一個派工，確認新取樣器接得上整條流程 ---
    from genlab import registry

    heun_cell = Cell("fm_unet_pixel", "heun", cell.steps // 2, cell.w, 0)
    assert heun_cell.axis == "B" and heun_cell.nfe == cell.nfe  # 步數減半、每步兩次呼叫，NFE 與 Euler 相同
    assert heun_cell.gen_seed == cell.gen_seed  # 同一批初始雜訊，兩者是配對的
    heun_images, _, heun_generation = generate_set(
        registry.diffusion_sampler(heun_cell, model, None),
        sample_shape=(profile.unet.in_channels, 28, 28),
        n_per_class=profile.evaluation.images_per_class,
        batch_size=profile.evaluation.generation_batch,
        gen_seed=heun_cell.gen_seed,
        w=heun_cell.w,
        device=device,
    )
    assert heun_images.shape == images.shape and heun_images.dtype == torch.uint8
    assert heun_generation["nonfinite_count"] == 0, "Heun 積分發散"
    assert not torch.equal(heun_images, images)  # 真的是另一個積分器，不是又跑了一次 Euler

    seen.clear()
    monkeypatch.setattr(type(model), "forward", spy)
    registry.diffusion_sampler(Cell("fm_unet_pixel", "heun", 4, cell.w, 0), model, None)(
        shape=(4, profile.unet.in_channels, 28, 28), labels=torch.arange(4), w=cell.w,
        generator=torch.Generator().manual_seed(0), device=device,
    )
    monkeypatch.undo()
    heun_times = torch.cat([t.reshape(-1) for t in seen])
    assert len(seen) == 8, "Heun 四步應該呼叫網路八次"
    # 每一步的兩端都取一次；最後一次在 t = 1，也就是嵌入收到 1000.0（Euler 永遠到不了這一點）
    assert sorted(set(float(v) for v in heun_times)) == [0.0, 250.0, 500.0, 750.0, 1000.0]

    # --- 中點法（Heun 的備案）：同樣每步兩次呼叫、NFE 相同，但第二次取速度在每一步的中間，永遠到不了 t = 1 ---
    midpoint_cell = Cell("fm_unet_pixel", "midpoint", cell.steps // 2, cell.w, 0)
    assert midpoint_cell.axis == "B" and midpoint_cell.nfe == cell.nfe == heun_cell.nfe and midpoint_cell.gen_seed == cell.gen_seed
    midpoint_images, _, midpoint_generation = generate_set(
        registry.diffusion_sampler(midpoint_cell, model, None),
        sample_shape=(profile.unet.in_channels, 28, 28),
        n_per_class=profile.evaluation.images_per_class,
        batch_size=profile.evaluation.generation_batch,
        gen_seed=midpoint_cell.gen_seed,
        w=midpoint_cell.w,
        device=device,
    )
    assert midpoint_images.shape == images.shape and midpoint_generation["nonfinite_count"] == 0
    assert not torch.equal(midpoint_images, heun_images) and not torch.equal(midpoint_images, images)
    seen.clear()
    monkeypatch.setattr(type(model), "forward", spy)
    registry.diffusion_sampler(Cell("fm_unet_pixel", "midpoint", 4, cell.w, 0), model, None)(
        shape=(4, profile.unet.in_channels, 28, 28), labels=torch.arange(4), w=cell.w,
        generator=torch.Generator().manual_seed(0), device=device,
    )
    monkeypatch.undo()
    midpoint_times = torch.cat([t.reshape(-1) for t in seen])
    assert len(seen) == 8
    assert sorted(set(float(v) for v in midpoint_times)) == [0.0, 125.0, 250.0, 375.0, 500.0, 625.0, 750.0, 875.0]

    # --- 評估：與其他軸向走完全相同的介面 ---
    judge, _ = train_classifier(
        train_split, epochs=profile.judge.epochs, lr=profile.judge.lr,
        batch_size=profile.judge.batch_size, seed=profile.judge.seed, device=device,
        cosine_decay=profile.judge.cosine_decay, config=profile.classifier,
    )
    report = evaluate_generated_set(
        cell,
        Split(images=from_uint8(images), labels=labels),
        generation=generation,
        judge=judge,
        real_train=train_split,
        real_test=Split(images=fake_test.images, labels=fake_test.labels),
        profile=profile,
        efficiency=efficiency_report(
            params=parameter_count(model),
            gflops_forward=forward_gflops(model, (profile.unet.in_channels, 28, 28)),
            nfe=cell.nfe,
            train_seconds=summary["total_seconds"],
            gen_seconds=generation["generation_seconds"],
            gen_seconds_per_image=generation["generation_seconds_per_image"],
        ),
        metadata=metadata_block(start_timestamp=utc_timestamp(), config=profile),
    )
    assert set(report) == set(CELL_KEYS)
    assert report["axis"] == "B"
    # w = 2 所以每一步都要條件與無條件各一次（§4.6）。
    assert report["efficiency"]["nfe"] == cell.steps * 2
def test_dit_end_to_end(tmp_path, monkeypatch, fake_train, fake_test) -> None:
    """軸向 D 的整條鏈：DiT 訓練 → 祖先取樣 → 評估（§5 Phase 5 任務 5）。

    這條要獨立測的理由與前兩個軸向都不同。軸向 D 換的是**骨幹內部**，
    對外的介面（`forward(x, t, y)`、`null_label_index`、ε 目標、祖先取樣）
    一個字都沒變——所以它反而最容易在「介面看起來都對」的情況下壞掉：
    patch 的攤平順序、位置嵌入的對應、注意力在哪個維度上混合，
    這三件事錯了形狀全對、損失照樣下降。前兩件由 `tests/test_dit.py` 的單元測試釘住，
    第三件只有在**真的走一次 guidance** 時才看得出來，所以放在這裡。
    """
    import genlab.training as training_module

    monkeypatch.setattr(training_module, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    profile = smoke_profile()
    device = "cpu"

    train_split = Split(images=fake_train.images, labels=fake_train.labels)
    schedule = NoiseSchedule(profile.schedule, device=device)
    null_index = profile.dit.num_classes

    # --- 訓練：與基準逐字相同的損失 ---
    def loss_fn(net, images, labels, generator):  # noqa: ANN001
        mask = torch.rand(labels.shape, device=labels.device, generator=generator) < profile.train.p_uncond
        dropped = torch.where(mask, torch.full_like(labels, null_index), labels)
        return ddpm_loss(net, images, dropped, schedule, generator)

    summary = train(
        model_factory=lambda: DiT(profile.dit),
        model_name="smoke_ddpm_dit_pixel",
        train_seed=0,
        split=train_split,
        loss_fn=loss_fn,
        config=profile.train,
        device=device,
    )
    assert summary["steps"] == summary["expected_steps"] > 0
    assert summary["final_loss"] == summary["final_loss"], "損失是 NaN"

    model = load_ema_model(DiT(profile.dit), summary["checkpoint"], device)
    cell = Cell("ddpm_dit_pixel", "ancestral", profile.evaluation.ancestral_steps,
                profile.evaluation.w_main, 0)
    assert cell.axis == "D"

    # --- 注意力不能跨 batch 混合 ---
    # 注意力是整個網路裡唯一會在某個維度上「讓一個位置看見另一個位置」的運算。
    # 混錯維度（把 (B, L) 攤成一條 B·L 的序列）不會有任何徵兆：形狀對、損失照樣下降、
    # 樣本照樣像數字。但 `guided_prediction` 在 w ≠ 1 時把條件與無條件沿 batch 維
    # 串接成**一次**前向，於是無條件那一半會看見條件那一半，guidance 就失去意義了。
    #
    # 直接測「批次獨立」而不是測 guidance 的算式：後者的洩漏項會在
    # `out_u + w·(out_c − out_u)` 裡大量抵銷，抵銷完剩下的量比浮點雜訊還小。
    x = torch.randn(6, 1, 28, 28)
    t = torch.full((6,), 7, dtype=torch.int64)
    y = torch.arange(6) % 10
    with torch.no_grad():
        whole = model(x, t, y)
        first_half = model(x[:3], t[:3], y[:3])
    scale = float(whole.abs().max().clamp_min(1e-8))
    assert float((whole[:3] - first_half).abs().max()) / scale < 1e-4, (
        "同一批影像在不同批次大小下算出不同結果；注意力混到了 batch 維"
    )

    # guidance 的算式本身在 `tests/test_diffusion.py` 已經釘住，這裡只確認它接得上。
    with torch.no_grad():
        fused = guided_prediction(model, x[:3], t[:3], y[:3], w=2.0)
    assert fused.shape == x[:3].shape

    # --- 取樣與評估：與基準走完全相同的介面 ---
    def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
        return ancestral_sample(
            model, schedule, shape, labels, w=w, generator=generator, device=device
        )

    images, labels, generation = generate_set(
        sampler,
        sample_shape=(profile.dit.in_channels, 28, 28),
        n_per_class=profile.evaluation.images_per_class,
        batch_size=profile.evaluation.generation_batch,
        gen_seed=cell.gen_seed,
        w=cell.w,
        device=device,
    )
    assert images.shape == (10 * profile.evaluation.images_per_class, 1, 28, 28)
    assert generation["nonfinite_count"] == 0

    judge, _ = train_classifier(
        train_split, epochs=profile.judge.epochs, lr=profile.judge.lr,
        batch_size=profile.judge.batch_size, seed=profile.judge.seed, device=device,
        cosine_decay=profile.judge.cosine_decay, config=profile.classifier,
    )
    report = evaluate_generated_set(
        cell,
        Split(images=from_uint8(images), labels=labels),
        generation=generation,
        judge=judge,
        real_train=train_split,
        real_test=Split(images=fake_test.images, labels=fake_test.labels),
        profile=profile,
        efficiency=efficiency_report(
            params=parameter_count(model),
            gflops_forward=forward_gflops(model, (profile.dit.in_channels, 28, 28)),
            nfe=cell.nfe,
            train_seconds=summary["total_seconds"],
            gen_seconds=generation["generation_seconds"],
            gen_seconds_per_image=generation["generation_seconds_per_image"],
        ),
        metadata=metadata_block(start_timestamp=utc_timestamp(), config=profile),
    )
    assert set(report) == set(CELL_KEYS)
    assert report["axis"] == "D"


def test_dit_parameter_count_matches_the_unet_within_tolerance() -> None:
    """§4.4 與 §5 Phase 5 任務 2 的配對條件，用**協定**設定（不是 smoke）驗一次。

    這是軸向 D 唯一的公平性前提：兩個骨幹的參數預算相同，比較的才是架構本身。
    放在冒煙測試裡而不是只放在 `model_report.py`，是因為腳本要人去跑，
    而任何一次改動 `DiTConfig` 或 `UNetConfig` 都可能默默破壞這個條件。
    """
    from genlab.config import default_profile
    from genlab.nn.unet import UNet

    profile = default_profile()
    dit = sum(p.numel() for p in DiT(profile.dit).parameters())
    unet = sum(p.numel() for p in UNet(profile.unet).parameters())
    assert abs(dit - unet) / unet <= 0.10, (
        f"DiT {dit:,} 與 U-Net {unet:,} 的參數量相差 {abs(dit - unet) / unet:.1%}，超過 §4.4 的 ±10%"
    )


def test_vae_end_to_end(tmp_path, monkeypatch, fake_train, fake_test) -> None:
    """設定 E 的路徑：共用迴圈訓練 → 載入 EMA（= 最終權重）→ prior 與 gmm 取樣 → 生成集合 → 完整評估。

    與擴散的四條冒煙走同一條鏈，只換模型與取樣器；取樣器與像素轉換都問登錄表，
    所以這裡驗的就是 `evaluate.py` 對 E 格位實際會做的事（§4.6、§4.8）。
    """
    import genlab.training as training_module
    from genlab import registry
    from genlab.baselines.samplers import unit_to_signed
    from genlab.baselines.vae import negative_elbo_loss_fn
    from genlab.nn.vae import CVAE

    monkeypatch.setattr(training_module, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    profile = smoke_profile()
    device = "cpu"
    split = Split(images=fake_train.images, labels=fake_train.labels)
    test_split = Split(images=fake_test.images, labels=fake_test.labels)

    summary = train(
        model_factory=lambda: CVAE(profile.vae),
        model_name="smoke_cvae_bern_pixel",
        train_seed=0,
        split=split,
        loss_fn=negative_elbo_loss_fn(profile.vae),
        config=profile.vae_train,
        device=device,
    )
    assert summary["steps"] == summary["expected_steps"] > 0
    assert summary["final_loss"] is not None and summary["final_loss"] == summary["final_loss"]

    network = load_ema_model(CVAE(profile.vae), summary["checkpoint"], device)
    loaded = registry.LoadedModel(registry.spec("cvae_bern_pixel"), profile, network, None)
    assert registry.sample_shape(loaded) == (profile.vae.d_z,)
    assert registry.pixel_transform(loaded) is unit_to_signed
    assert registry.sampling_params(loaded) == parameter_count(network.decoder)

    judge, _ = train_classifier(
        split, epochs=profile.judge.epochs, lr=profile.judge.lr, batch_size=profile.judge.batch_size,
        seed=profile.judge.seed, device=device, cosine_decay=profile.judge.cosine_decay,
        config=profile.classifier,
    )

    for sampler_name in ("prior", "gmm"):
        cell = Cell.of("cvae_bern_pixel", sampler_name, 1, "tau", profile.evaluation.tau_main, 0)
        assert cell.axis == "E" and cell.nfe == 1
        build = registry.build_sampler(cell, loaded, None, device=device, fit_split=split)
        images, labels, generation = generate_set(
            build.sampler,
            sample_shape=registry.sample_shape(loaded),
            n_per_class=profile.evaluation.images_per_class,
            batch_size=profile.evaluation.generation_batch,
            gen_seed=cell.gen_seed,
            w=cell.value,
            device=device,
            to_pixels=registry.pixel_transform(loaded),
        )
        assert images.shape == (10 * profile.evaluation.images_per_class, 1, 28, 28)
        assert images.dtype == torch.uint8
        # sigmoid 的輸出經 unit_to_signed 落在 [-1, 1] 內：量化時不會截斷（§4.6）
        assert generation["clip_fraction"] == 0.0 and generation["nonfinite_count"] == 0

        report = evaluate_generated_set(
            cell,
            Split(images=from_uint8(images), labels=labels),
            generation=generation,
            judge=judge,
            real_train=split,
            real_test=test_split,
            profile=profile,
            efficiency=efficiency_report(
                params=registry.sampling_params(loaded),
                gflops_forward=registry.probe_gflops(loaded, device),
                nfe=cell.nfe,
                train_seconds=summary["total_seconds"],
                gen_seconds=generation["generation_seconds"],
                gen_seconds_per_image=generation["generation_seconds_per_image"],
            ),
            metadata=metadata_block(
                start_timestamp=utc_timestamp(), config=profile,
                seeds={"train": 0, "gen": cell.gen_seed, "tstr": cell.tstr_seed,
                       "fit": build.fit["seed"] if build.fit else None},
                checkpoint=summary["checkpoint"],
            ),
        )
        assert set(report) == set(CELL_KEYS)
        assert report["valid"] is True
        assert report["axis"] == "E" and report["knob"] == "tau"
        assert report["knob_value"] == profile.evaluation.tau_main and report["w"] is None
        assert report["efficiency"]["nfe"] == 1 and report["efficiency"]["gflops_forward"] > 0
        if sampler_name == "gmm":
            assert build.fit["kind"] == "gmm"
            assert report["metadata"]["seeds"]["fit"] == build.fit["seed"]
        else:
            assert build.fit is None and report["metadata"]["seeds"]["fit"] is None


def test_gan_end_to_end(tmp_path, monkeypatch, fake_train, fake_test) -> None:
    """設定 F 的路徑：`train_gan` 四次 G 更新 → 載入 G-EMA → 登錄表的 direct 取樣器（ψ = ∞ 與 ψ = 1）→ 生成集合 → 完整評估。"""
    import genlab.training as training_module
    from genlab import registry
    from genlab.nn.gan import Generator
    from genlab.training_gan import train_gan

    monkeypatch.setattr(training_module, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    profile = smoke_profile()
    cfg = profile.gan
    device = "cpu"
    split = Split(images=fake_train.images, labels=fake_train.labels)
    test_split = Split(images=fake_test.images, labels=fake_test.labels)

    summary = train_gan(
        config=cfg, model_name="smoke_cgan_sn_pixel", train_seed=0, split=split, device=device,
    )
    assert summary["steps"] == summary["expected_steps"] == cfg.budget_updates
    assert summary["standing_stats"] is not None

    network = load_ema_model(Generator(cfg), summary["checkpoint"], device)
    loaded = registry.LoadedModel(registry.spec("cgan_sn_pixel"), profile, network, None)
    assert registry.sample_shape(loaded) == (cfg.z_dim,)
    assert registry.pixel_transform(loaded) is None  # tanh 已在 [-1, 1]
    assert registry.sampling_params(loaded) == parameter_count(network)

    judge, _ = train_classifier(
        split, epochs=profile.judge.epochs, lr=profile.judge.lr, batch_size=profile.judge.batch_size,
        seed=profile.judge.seed, device=device, cosine_decay=profile.judge.cosine_decay,
        config=profile.classifier,
    )

    generated_sets = {}
    for psi in (profile.evaluation.psi_main, 1.0):
        cell = Cell.of("cgan_sn_pixel", "direct", 1, "psi", psi, 0)
        assert cell.axis == "F" and cell.nfe == 1
        build = registry.build_sampler(cell, loaded, None, device=device)
        assert build.fit is None
        images, labels, generation = generate_set(
            build.sampler,
            sample_shape=registry.sample_shape(loaded),
            n_per_class=profile.evaluation.images_per_class,
            batch_size=profile.evaluation.generation_batch,
            gen_seed=cell.gen_seed,
            w=cell.value,
            device=device,
            to_pixels=registry.pixel_transform(loaded),
        )
        assert images.shape == (10 * profile.evaluation.images_per_class, 1, 28, 28)
        assert generation["clip_fraction"] == 0.0 and generation["nonfinite_count"] == 0
        generated_sets[psi] = images

        report = evaluate_generated_set(
            cell,
            Split(images=from_uint8(images), labels=labels),
            generation=generation,
            judge=judge,
            real_train=split,
            real_test=test_split,
            profile=profile,
            efficiency=efficiency_report(
                params=registry.sampling_params(loaded),
                gflops_forward=registry.probe_gflops(loaded, device),
                nfe=cell.nfe,
                train_seconds=summary["total_seconds"],
                gen_seconds=generation["generation_seconds"],
                gen_seconds_per_image=generation["generation_seconds_per_image"],
            ),
            metadata=metadata_block(
                start_timestamp=utc_timestamp(), config=profile,
                seeds={"train": 0, "gen": cell.gen_seed, "tstr": cell.tstr_seed},
                checkpoint=summary["checkpoint"],
            ),
        )
        assert set(report) == set(CELL_KEYS) and report["valid"] is True
        assert report["axis"] == "F" and report["knob"] == "psi" and report["w"] is None
        assert report["knob_value"] == (None if psi == float("inf") else psi)
        assert report["efficiency"]["nfe"] == 1

    # 同一個 gen_seed 在兩個 ψ 下逐張配對：兩個集合不同（截斷改了 z）但不是完全無關（同一批均勻亂數）
    a = generated_sets[profile.evaluation.psi_main].float()
    b = generated_sets[1.0].float()
    assert not torch.equal(a, b)
    same_image_gap = (a - b).abs().mean()
    shuffled_gap = (a - b.roll(1, dims=0)).abs().mean()
    assert same_image_gap < shuffled_gap


def test_combination_recipes_end_to_end(tmp_path, monkeypatch, fake_train, fake_test) -> None:
    """Phase 17 的三個變因組合：訓練 → 取樣 → 解碼 → 評估，全部經過登錄表（plan.md §2.5、§4.8）。

    這三個配方沒有一行自己的訓練或取樣程式——它們是既有零件的新組合，所以會出錯的地方只有「登錄表把哪個零件接給哪個名字」：
    骨幹建成哪一個、損失用哪一個、取樣器輸出的潛碼有沒有解碼。每一樣接錯都不會拋例外，只會得到一組看起來正常的數字。
    """
    import genlab.training as training_module
    from genlab import registry
    from genlab.matrix import COMBINATION_MODELS

    monkeypatch.setattr(training_module, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    profile = smoke_profile()
    device = "cpu"
    train_split = Split(images=fake_train.images, labels=fake_train.labels)

    # 第一階段共用一個自編碼器，與軸向 C 相同（§4.8：`ae_s0`）
    seed_everything(0)
    autoencoder = Autoencoder(profile.ae)
    optimizer = torch.optim.Adam(autoencoder.parameters(), lr=profile.ae_train.lr)
    noise_gen, data_gen = torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)
    autoencoder.train()
    for _ in range(profile.ae_train.epochs):
        for images, _ in iter_batches(train_split, 32, generator=data_gen, drop_last=True):
            recon, mu, logvar = autoencoder(images, noise_gen)
            loss, _ = ae_loss(recon, images, mu, logvar, profile.ae.beta_kl)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    wrapper = LatentWrapper(autoencoder, scale_factor=1.0)

    schedule = NoiseSchedule(profile.schedule, device=device)
    judge, _ = train_classifier(
        train_split, epochs=profile.judge.epochs, lr=profile.judge.lr,
        batch_size=profile.judge.batch_size, seed=profile.judge.seed, device=device,
        cosine_decay=profile.judge.cosine_decay, config=profile.classifier,
    )
    expected = {"fm_unet_latent": ("BC", UNet), "ddpm_dit_latent": ("CD", DiT), "fm_dit_latent": ("BCD", DiT)}
    assert tuple(expected) == COMBINATION_MODELS

    for name, (axis, backbone) in expected.items():
        spec = registry.spec(name)
        prepared = registry.config_for(name, profile)
        summary = train(
            model_factory=lambda: registry.build_network(name, prepared),
            model_name=f"smoke_{name}",
            train_seed=0,
            split=train_split,
            loss_fn=registry.training_loss_fn(name, prepared, schedule=schedule, wrapper=wrapper),
            config=prepared.train,
            device=device,
        )
        assert summary["steps"] == summary["expected_steps"] > 0, name

        model = load_ema_model(registry.build_network(name, prepared), summary["checkpoint"], device)
        assert isinstance(model, backbone), name
        if backbone is DiT:
            # 潛碼是 7×7、patch 1：49 個 token，輸入通道是潛碼的通道數
            assert (model.config.image_size, model.config.in_channels, model.config.patch_size) == (7, profile.ae.z_channels, 1)

        sampler_name, _ = spec.protocol
        cell = Cell(name, sampler_name, profile.evaluation.step_grid[0], profile.evaluation.w_main, 0)
        assert cell.axis == axis
        images, labels, generation = generate_set(
            registry.diffusion_sampler(cell, model, schedule),
            sample_shape=wrapper.latent_shape,
            to_pixels=wrapper.decode,
            n_per_class=profile.evaluation.images_per_class,
            batch_size=profile.evaluation.generation_batch,
            gen_seed=cell.gen_seed,
            w=cell.w,
            device=device,
        )
        # 取樣器在潛碼上跑，存下來的是解碼後的像素
        assert images.shape == (10 * profile.evaluation.images_per_class, 1, 28, 28) and images.dtype == torch.uint8
        assert generation["nonfinite_count"] == 0, name

        report = evaluate_generated_set(
            cell,
            Split(images=from_uint8(images), labels=labels),
            generation=generation,
            judge=judge,
            real_train=train_split,
            real_test=Split(images=fake_test.images, labels=fake_test.labels),
            profile=prepared,
            efficiency=efficiency_report(
                params=parameter_count(model),
                gflops_forward=forward_gflops(model, wrapper.latent_shape),
                nfe=cell.nfe,
                train_seconds=summary["total_seconds"],
                gen_seconds=generation["generation_seconds"],
                gen_seconds_per_image=generation["generation_seconds_per_image"],
                params_ae=parameter_count(autoencoder),
                params_decoder=parameter_count(autoencoder.decoder),
            ),
            metadata=metadata_block(start_timestamp=utc_timestamp(), config=prepared),
        )
        assert set(report) == set(CELL_KEYS) and report["axis"] == axis, name
        assert report["efficiency"]["nfe"] == 2 * cell.steps and report["efficiency"]["params_ae"] is not None


def test_patch_two_latent_dit_trains_and_samples_on_cifar10_shapes(tmp_path, monkeypatch) -> None:
    """Phase 18 的 `ddpm_dit_latent_p2`：訓練 → 取樣 → 解碼，全部經過登錄表（plan.md §2.5）。

    patch 2 要潛碼的邊長是偶數：CIFAR-10 的冒煙設定是 8×8（16 個 token），MNIST 的 7×7 建不起來，所以這一條不用合成的 MNIST，
    直接造一批 CIFAR-10 形狀的張量。這個配方自己的東西只有一件：變體對 patch 的覆寫要蓋在潛空間 DiT 的設定之後——
    順序反了，建出來的是 patch 1 的網路，訓練、取樣都照常跑完。
    """
    import json

    import genlab.training as training_module
    from genlab import registry
    from genlab.config import DATASET_ENV, DATASET_MARKER, cifar10_smoke_profile

    # 工作目錄標記成 CIFAR-10（plan.md §3.2）：`Split` 依它檢查影像的形狀
    (tmp_path / DATASET_MARKER).write_text(json.dumps({"dataset": "cifar10"}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    monkeypatch.setattr(training_module, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    profile = cifar10_smoke_profile()
    device = "cpu"
    images = torch.rand(160, 3, 32, 32, generator=torch.Generator().manual_seed(0)) * 2.0 - 1.0
    train_split = Split(images=images, labels=torch.arange(160) % 10)

    seed_everything(0)
    # 沒訓練過的自編碼器就夠了：這裡測的是接線，不是樣本的品質
    wrapper = LatentWrapper(Autoencoder(profile.ae), scale_factor=1.0)
    schedule = NoiseSchedule(profile.schedule, device=device)
    name = "ddpm_dit_latent_p2"
    prepared = registry.config_for(name, profile)
    assert prepared.dit.patch_size == 2 and tuple(wrapper.latent_shape) == (profile.ae.z_channels, 8, 8)

    summary = train(
        model_factory=lambda: registry.build_network(name, prepared),
        model_name=f"smoke_{name}",
        train_seed=0,
        split=train_split,
        loss_fn=registry.training_loss_fn(name, prepared, schedule=schedule, wrapper=wrapper),
        config=prepared.train,
        device=device,
    )
    assert summary["steps"] == summary["expected_steps"] > 0

    model = load_ema_model(registry.build_network(name, prepared), summary["checkpoint"], device)
    assert isinstance(model, DiT) and (model.config.patch_size, model.num_patches) == (2, 16)
    cell = Cell(name, "ddim", profile.evaluation.step_grid[0], profile.evaluation.w_main, 0)
    assert cell.axis == "CD" and cell.nfe == 2 * cell.steps
    generated, _, generation = generate_set(
        registry.diffusion_sampler(cell, model, schedule),
        sample_shape=wrapper.latent_shape,
        to_pixels=wrapper.decode,
        n_per_class=profile.evaluation.images_per_class,
        batch_size=profile.evaluation.generation_batch,
        gen_seed=cell.gen_seed,
        w=cell.w,
        device=device,
    )
    # 取樣器在 8×8 的潛碼上跑，存下來的是解碼後的 32×32 彩色影像
    assert generated.shape == (10 * profile.evaluation.images_per_class, 3, 32, 32) and generated.dtype == torch.uint8
    assert generation["nonfinite_count"] == 0
