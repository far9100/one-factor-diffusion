# GAN 的訓練迴圈（plan.md §4.5）：雙優化器、n_dis、G-EMA、FD 探針、standing statistics、續跑。
"""設定 F 與診斷 F0 共用這一個迴圈；差別全在 `GANConfig` 裡。

不共用 `training.train()` 是因為 GAN 的一步不是「一個損失、一個優化器」：每次 G 更新前有 n_dis 次 D 更新，
兩個網路各自的優化器、各自的損失曲線。共用的是真正共用的部分——`EMA`、`LossCurve`、`run_snapshot`、
checkpoint 的命名與播種規則——所以 checkpoint 的 `ema` 就是 G-EMA，`load_ema_model(Generator(cfg), path)`
直接可用，D 與它的優化器放在額外的鍵裡。

預算以 G 的更新數計，與其他網路的參數更新數相同（MNIST 是 18,720 次、一個 epoch 468 次；CIFAR-10 一個 epoch 390 次，
主資料集共 74,880 次）；n_dis = 2 時一個 epoch 恰好是兩遍資料——資料由 `BatchCycler` 供應，用完就重新排列，(order, cursor) 進 checkpoint。
每次 G 更新：n_dis 次 D 步，各一批真實影像配一批生成影像（生成的標籤用真實批次的標籤），
再一批新的 z 做 G 步（標籤沿用最後一批真實的）。

隨機流：資料順序來自 `data|{model}|s{seed}`，每一個 z 來自 `noise|{model}|s{seed}`，F0 的 dropout 走全域 RNG，
全域 RNG 的狀態也進 checkpoint——續跑才是同一條軌跡。

每個 epoch 結束（碼錶停了之後）跑 FD 探針：EMA 生成器對固定的 2,000 個 z 生成、走 uint8 來回、進 judge、
對真實測試集的特徵算 FD。它是 §5 閘門 G-F(iii) 的收斂診斷，2,000 對 10,000 的數字不與格位的 FD 比較。

訓練結束、寫最終 checkpoint 前，把 EMA 生成器的 BatchNorm 統計量在 `standing_stats_batches` 批 z 上重算
（Brock et al. 2019 App. C.1）：EMA 的 buffer 是 live G 的 running statistics 的複本，配的不是平均後的權重。
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor, nn

from genlab.baselines.gan import (
    learning_rate_at,
    make_losses,
    momentum_at,
    orthogonal_regularisation,
    r1_penalty,
)
from genlab.baselines.samplers import unit_to_signed
from genlab.baselines.vae import to_unit
from genlab.config import GANConfig
from genlab.data import Split, from_uint8, to_uint8
from genlab.eval.feature_metrics import feature_stats, frechet_distance
from genlab.nn.classifier import Classifier, embed
from genlab.nn.gan import build_discriminator, build_generator
from genlab.training import (
    EMA,
    LossCurve,
    checkpoint_paths,
    data_generator_seed,
    noise_generator_seed,
    run_snapshot,
)
from genlab.utils import derive_seed, seed_everything


# --------------------------------------------------------------------------------------
# 資料與雜訊
# --------------------------------------------------------------------------------------


class BatchCycler:
    """無窮的批次來源：每輪重新排列，不足一批的尾巴丟掉，(order, cursor) 可存可還原。

    `data.iter_batches` 是一個 epoch 一個迭代器；GAN 的 epoch 以 G 更新數定義，
    與資料的一輪不對齊（n_dis = 2 時一個 epoch 是兩輪），所以這裡要一個跨輪的游標。
    """

    def __init__(self, split: Split, batch_size: int, generator: torch.Generator) -> None:
        self.split = split
        self.batch_size = batch_size
        self.generator = generator
        self.order: Tensor | None = None
        self.cursor = 0
        self.passes = 0

    def next(self) -> tuple[Tensor, Tensor]:
        if self.order is None or self.cursor + self.batch_size > len(self.split):
            self.order = torch.randperm(len(self.split), generator=self.generator)
            self.cursor = 0
            self.passes += 1
        index = self.order[self.cursor : self.cursor + self.batch_size].to(self.split.images.device)
        self.cursor += self.batch_size
        return self.split.images[index], self.split.labels[index]

    def state_dict(self) -> dict:
        return {"order": self.order, "cursor": self.cursor, "passes": self.passes}

    def load_state_dict(self, state: dict) -> None:
        self.order = state["order"]
        self.cursor = int(state["cursor"])
        self.passes = int(state.get("passes", 0))


def sample_z(n: int, config: GANConfig, generator: torch.Generator, device: torch.device | str) -> Tensor:
    """訓練用的 z：主設定 N(0, I)，F0 是 U[−1, 1]。取樣時的截斷版在 `baselines/samplers.py`。"""
    if config.z_distribution == "normal":
        return torch.randn((n, config.z_dim), generator=generator, device=device)
    if config.z_distribution == "uniform":
        return torch.rand((n, config.z_dim), generator=generator, device=device) * 2.0 - 1.0
    raise ValueError(f"未知的 z 分布 {config.z_distribution!r}")


def discriminator_input(images: Tensor, generator: nn.Module) -> Tensor:
    """D 看的值域跟著 G 的輸出走：tanh 的 G 配 [-1, 1] 的真實影像，sigmoid 的 F0 配 [0, 1]。"""
    return to_unit(images) if generator.output_range == "unit" else images


def to_pixels(samples: Tensor, generator: nn.Module) -> Tensor:
    """G 的輸出到儲存值域 [-1, 1]（與 `registry.pixel_transform` 對這兩個家族的規則相同）。"""
    return unit_to_signed(samples) if generator.output_range == "unit" else samples


# --------------------------------------------------------------------------------------
# 優化器與排程
# --------------------------------------------------------------------------------------


def make_optimizer(parameters, config: GANConfig) -> torch.optim.Optimizer:  # noqa: ANN001
    if config.optimizer == "adam":
        return torch.optim.Adam(parameters, lr=config.lr, betas=config.betas)
    if config.optimizer == "sgd":
        return torch.optim.SGD(parameters, lr=config.lr, momentum=config.momentum_start)
    raise ValueError(f"未知的優化器 {config.optimizer!r}")


def apply_schedule(optimizer: torch.optim.Optimizer, config: GANConfig, step: int, total_steps: int) -> None:
    """第 `step` 次 G 更新用的學習率（與 SGD 的動量）寫進 optimizer；主設定的常數學習率不受影響。"""
    lr = learning_rate_at(config, step)
    for group in optimizer.param_groups:
        group["lr"] = lr
        if config.optimizer == "sgd":
            group["momentum"] = momentum_at(config, step, total_steps)


# --------------------------------------------------------------------------------------
# FD 探針與 standing statistics
# --------------------------------------------------------------------------------------


class FDProbe:
    """每個 epoch 對同一批 z 生成 `fd_probe_samples` 張，算對真實測試集特徵的 FD。

    z 與標籤只抽一次（種子 `fd_probe|{model}|s{seed}`），曲線才是配對的：
    每個 epoch 換一批 z 的話，曲線混著「模型變了」與「這批 z 比較好畫」兩件事。
    影像走與評估相同的 uint8 來回。
    """

    # 訓練摘要的 `probe_fixed_noise`（§4.5）：z 與標籤只在建構時抽一次，每次呼叫前切到 eval()
    # （F0 的 dropout 關閉、BN 用 running statistics），跨 epoch 沒有抽樣雜訊，曲線只隨權重動。
    fixed_noise = True

    def __init__(
        self,
        judge: Classifier,
        real_test: Split,
        config: GANConfig,
        *,
        model_name: str,
        train_seed: int,
        device: torch.device | str,
        ridge: float,
        batch_size: int = 500,
    ) -> None:
        self.judge = judge
        self.ridge = ridge
        self.batch_size = batch_size
        self.mu_real, self.sigma_real = feature_stats(embed(judge, real_test.images), ridge=ridge)
        per_class = config.fd_probe_samples // config.num_classes
        self.labels = torch.arange(config.num_classes, device=device).repeat_interleave(per_class)
        self.seed_key = f"fd_probe|{model_name}|s{train_seed}"
        generator = torch.Generator(device=device).manual_seed(derive_seed(self.seed_key))
        self.z = sample_z(self.labels.shape[0], config, generator, device)

    @torch.no_grad()
    def __call__(self, ema_generator: nn.Module) -> float:
        ema_generator.eval()
        pixels = []
        for start in range(0, self.z.shape[0], self.batch_size):
            out = ema_generator(self.z[start : start + self.batch_size], self.labels[start : start + self.batch_size])
            pixels.append(to_pixels(out, ema_generator))
        images = from_uint8(to_uint8(torch.cat(pixels)))
        mu, sigma = feature_stats(embed(self.judge, images), ridge=self.ridge)
        return frechet_distance(self.mu_real, self.sigma_real, mu, sigma)


@torch.no_grad()
def recompute_standing_statistics(
    generator: nn.Module, config: GANConfig, *, model_name: str, train_seed: int, device: torch.device | str
) -> dict | None:
    """把生成器所有 BatchNorm 的 running statistics 換成 `standing_stats_batches` 批 z 上的累積平均。

    `momentum = None` 讓 PyTorch 的 BN 做累積平均（每批等權），批次是 `batch_size` 個 N(0, I) 的 z
    （ψ = ∞，與取樣時的分布相同）配輪轉的標籤。沒有 BN（F0）或批數為 0 時什麼都不做、回 None。
    """
    norms = [m for m in generator.modules() if isinstance(m, nn.BatchNorm2d)]
    if not norms or config.standing_stats_batches <= 0:
        return None
    seed_key = f"standing|{model_name}|s{train_seed}"
    rng = torch.Generator(device=device).manual_seed(derive_seed(seed_key))
    for bn in norms:
        bn.reset_running_stats()
        bn.momentum = None
    generator.train()
    for batch in range(config.standing_stats_batches):
        labels = (torch.arange(config.batch_size, device=device) + batch * config.batch_size) % config.num_classes
        generator(sample_z(config.batch_size, config, rng, device), labels)
    generator.eval()
    for bn in norms:
        bn.momentum = 0.1
    return {
        "batches": config.standing_stats_batches,
        "batch_size": config.batch_size,
        "seed": derive_seed(seed_key),
        "seed_key": seed_key,
        "batchnorm_layers": len(norms),
    }


# --------------------------------------------------------------------------------------
# 迴圈
# --------------------------------------------------------------------------------------


@dataclass
class GANState:
    step: int = 0
    epoch: int = 0
    total_seconds: float = 0.0
    peak_vram_bytes: int | None = None
    fd_curve: list[float] = field(default_factory=list)
    epoch_seconds: list[float] = field(default_factory=list)


def _global_rng_state() -> dict:
    return {
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_global_rng(state: dict) -> None:
    torch.set_rng_state(state["cpu"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def train_gan(
    *,
    config: GANConfig,
    model_name: str,
    train_seed: int,
    split: Split,
    device: torch.device | str,
    resume: bool = False,
    log_path: Path | None = None,
    loss_curve_stride: int = 100,
    snapshot_epochs: tuple[int, ...] = (),
    snapshot_fn: Callable[[nn.Module, int], None] | None = None,
    probe: Callable[[nn.Module], float] | None = None,
) -> dict:
    """跑完 `budget_updates` 次 G 更新，回傳摘要（欄位是擴散摘要的超集）。

    網路在播種之後才建構（與 `training.train()` 同一個理由）。`probe` 是 FD 探針（`FDProbe`），
    每個 epoch 在碼錶停掉之後、與快照同一層保護下呼叫；None 時 `fd_curve` 為 None。
    """
    device = torch.device(device)
    last_path, final_path = checkpoint_paths(model_name, train_seed)
    # 建的是 checkpoint 實際要落的目錄：`checkpoint_paths` 讀的是 training 模組的目錄常數，測試會把它換掉。
    last_path.parent.mkdir(parents=True, exist_ok=True)

    seed_everything(train_seed)
    generator = build_generator(config).to(device)
    discriminator = build_discriminator(config).to(device)
    opt_g = make_optimizer(generator.parameters(), config)
    opt_d = make_optimizer(discriminator.parameters(), config)
    ema = EMA(generator, config.ema_decay)
    d_loss_fn, g_loss_fn = make_losses(config.loss)

    data_gen = torch.Generator(device="cpu").manual_seed(data_generator_seed(model_name, train_seed))
    noise_gen = torch.Generator(device=device).manual_seed(noise_generator_seed(model_name, train_seed))
    cycler = BatchCycler(split, config.batch_size, data_gen)

    curve_g, curve_d = LossCurve(loss_curve_stride), LossCurve(loss_curve_stride)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    state = GANState()
    if resume and last_path.exists():
        # 讀到 CPU，理由同 `training.train`：generator 與全域 RNG 的狀態只收 CPU 的 ByteTensor（CHANGELOG 2026-09-17-04）
        payload = torch.load(last_path, map_location="cpu", weights_only=False)
        generator.load_state_dict(payload["model"])
        ema.load_state_dict(payload["ema"])
        discriminator.load_state_dict(payload["discriminator"])
        opt_g.load_state_dict(payload["optimizer"])
        opt_d.load_state_dict(payload["optimizer_d"])
        state = GANState(
            payload["step"], payload["epoch"], payload.get("total_seconds", 0.0), payload.get("peak_vram_bytes"),
            list(payload.get("fd_curve") or []), list(payload.get("epoch_seconds") or []),
        )
        curve_g.load_state_dict(payload["loss_curve_state"])
        curve_d.load_state_dict(payload["loss_curve_d_state"])
        data_gen.set_state(payload["data_generator_state"])
        noise_gen.set_state(payload["noise_generator_state"])
        cycler.load_state_dict(payload["cycler_state"])
        _restore_global_rng(payload["global_rng_state"])
        print(f"從 {last_path} 續跑：epoch {state.epoch}、step {state.step}")

    updates_per_epoch = config.budget_updates // config.epochs
    total_steps = updates_per_epoch * config.epochs

    log_rows: list[tuple[int, int, float, float]] = []
    last_epoch_g: list[float] = []
    last_epoch_d: list[float] = []

    generator.train()
    discriminator.train()
    for epoch in range(state.epoch, config.epochs):
        epoch_start = time.perf_counter()
        epoch_g: list[float] = []
        epoch_d: list[float] = []

        for _ in range(updates_per_epoch):
            apply_schedule(opt_d, config, state.step, total_steps)
            apply_schedule(opt_g, config, state.step, total_steps)

            d_values: list[float] = []
            labels = None
            for _ in range(config.n_dis):
                real, labels = cycler.next()
                real = real.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                # D 步只更新 D：生成影像不需要對 G 的梯度，在 no_grad 下產生可以省掉 G 的計算圖。
                with torch.no_grad():
                    fake = generator(sample_z(labels.shape[0], config, noise_gen, device), labels)
                real_in = discriminator_input(real, generator)
                if config.r1_gamma > 0:
                    real_in = real_in.detach().requires_grad_(True)
                d_real = discriminator(real_in, labels)
                d_fake = discriminator(fake, labels)
                loss_d = d_loss_fn(d_real, d_fake)
                if config.r1_gamma > 0:
                    loss_d = loss_d + r1_penalty(d_real, real_in, config.r1_gamma)
                opt_d.zero_grad(set_to_none=True)
                loss_d.backward()
                opt_d.step()
                d_values.append(float(loss_d.detach()))

            fake = generator(sample_z(labels.shape[0], config, noise_gen, device), labels)
            loss_g = g_loss_fn(discriminator(fake, labels))
            if config.orthogonal_beta > 0:
                loss_g = loss_g + orthogonal_regularisation(generator, config.orthogonal_beta)
            opt_g.zero_grad(set_to_none=True)
            opt_d.zero_grad(set_to_none=True)  # G 步的反向也會把梯度堆在 D 上，清掉
            loss_g.backward()
            opt_g.step()
            ema.update(generator)

            state.step += 1
            g_value = float(loss_g.detach())
            d_value = sum(d_values) / len(d_values)
            epoch_g.append(g_value)
            epoch_d.append(d_value)
            curve_g.add(state.step, g_value)
            curve_d.add(state.step, d_value)
            log_rows.append((epoch, state.step, g_value, d_value))

        state.epoch = epoch + 1
        elapsed = time.perf_counter() - epoch_start
        state.total_seconds += elapsed
        state.epoch_seconds.append(elapsed)
        last_epoch_g, last_epoch_d = epoch_g, epoch_d
        if device.type == "cuda":
            state.peak_vram_bytes = max(state.peak_vram_bytes or 0, int(torch.cuda.max_memory_allocated(device)))

        # 探針在碼錶停了之後、與快照同一層保護下跑：不進 total_seconds、不動全域 RNG、G 回到 train()。
        # 探針先於 checkpoint，這個 epoch 的 FD 才會進 checkpoint 的 fd_curve；快照在 checkpoint 之後。
        if probe is not None:
            fd_holder: list[float] = []
            run_snapshot(lambda ema_model, _e: fd_holder.append(float(probe(ema_model))), ema.shadow, state.epoch, generator)
            state.fd_curve.append(fd_holder[0])
        discriminator.train()

        mean_g = sum(epoch_g) / max(len(epoch_g), 1)
        mean_d = sum(epoch_d) / max(len(epoch_d), 1)
        fd_text = f"  fd {state.fd_curve[-1]:.2f}" if probe is not None else ""
        print(
            f"epoch {state.epoch}/{config.epochs}  loss_g {mean_g:.4f}  loss_d {mean_d:.4f}{fd_text}"
            f"  {elapsed:.1f}s  step {state.step}",
            flush=True,
        )

        torch.save(
            {
                "model": generator.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": opt_g.state_dict(),
                "discriminator": discriminator.state_dict(),
                "optimizer_d": opt_d.state_dict(),
                "step": state.step,
                "epoch": state.epoch,
                "total_seconds": state.total_seconds,
                "train_seed": train_seed,
                "data_generator_state": data_gen.get_state(),
                "noise_generator_state": noise_gen.get_state(),
                "cycler_state": cycler.state_dict(),
                "global_rng_state": _global_rng_state(),
                "loss_curve_state": curve_g.state_dict(),
                "loss_curve_d_state": curve_d.state_dict(),
                "fd_curve": list(state.fd_curve),
                "epoch_seconds": list(state.epoch_seconds),
                "peak_vram_bytes": state.peak_vram_bytes,
            },
            last_path,
        )

        # 快照在 checkpoint 寫完之後（與 training.py 相同）：中斷在快照裡也不會丟掉這個 epoch。
        if snapshot_fn is not None and state.epoch in snapshot_epochs:
            run_snapshot(snapshot_fn, ema.shadow, state.epoch, generator)

    standing = recompute_standing_statistics(
        ema.shadow, config, model_name=model_name, train_seed=train_seed, device=device
    )
    torch.save(
        {
            "model": generator.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": opt_g.state_dict(),
            "discriminator": discriminator.state_dict(),
            "optimizer_d": opt_d.state_dict(),
            "step": state.step,
            "epoch": state.epoch,
            "total_seconds": state.total_seconds,
            "train_seed": train_seed,
            "standing_stats": standing,
        },
        final_path,
    )

    if device.type == "cuda":
        state.peak_vram_bytes = max(state.peak_vram_bytes or 0, int(torch.cuda.max_memory_allocated(device)))

    if log_path is not None and log_rows:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not log_path.exists()
        with log_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if write_header:
                writer.writerow(["epoch", "step", "loss_g", "loss_d"])
            writer.writerows(log_rows)

    return {
        "params": sum(p.numel() for p in generator.parameters()),
        "params_discriminator": sum(p.numel() for p in discriminator.parameters()),
        "steps": state.step,
        "expected_steps": total_steps,
        "steps_per_epoch": updates_per_epoch,
        "epochs": state.epoch,
        "n_dis": config.n_dis,
        "data_passes": cycler.passes,
        "final_loss": last_epoch_g[-1] if last_epoch_g else None,
        "last_epoch_mean_loss": sum(last_epoch_g) / len(last_epoch_g) if last_epoch_g else None,
        "final_loss_d": last_epoch_d[-1] if last_epoch_d else None,
        "last_epoch_mean_loss_d": sum(last_epoch_d) / len(last_epoch_d) if last_epoch_d else None,
        "total_seconds": state.total_seconds,
        "epoch_seconds": list(state.epoch_seconds),
        "loss_curve": curve_g.values(),
        "loss_curve_d": curve_d.values(),
        "loss_curve_stride": curve_g.stride,
        "fd_curve": list(state.fd_curve) if probe is not None else None,
        "standing_stats": standing,
        "final_lr": learning_rate_at(config, state.step),
        "final_momentum": momentum_at(config, state.step - 1, total_steps) if config.optimizer == "sgd" else None,
        "peak_vram_bytes": state.peak_vram_bytes,
        "snapshot_epochs": list(snapshot_epochs),
        "checkpoint": str(final_path),
    }


__all__ = [
    "BatchCycler",
    "FDProbe",
    "GANState",
    "apply_schedule",
    "discriminator_input",
    "make_optimizer",
    "recompute_standing_statistics",
    "sample_z",
    "to_pixels",
    "train_gan",
]
