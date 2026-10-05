# 擴散網路與 VAE 共用的訓練迴圈（plan.md §4.5）。
"""一個訓練迴圈服務四個擴散模型，Phase 8 起也服務設定 E 的 VAE（§9 第 2 條）；GAN 走 `training_gan.py`。

單一變因設計的前提就在這裡：基準、Flow Matching、潛空間、DiT 用的是同一份
optimiser 設定、同一個訓練預算、同一套種子規則。如果每個模型各有一份訓練程式，
軸向之間的差異就可能來自「誰的訓練寫得比較好」而不是被替換的那一個變因。
模型與目標函數以參數傳入，其餘完全共用。

取樣與評估一律用 EMA 權重（§4.5）。EMA 不是可有可無的裝飾：擴散訓練的損失在
不同時間步之間跳動很大，單步權重帶有明顯的雜訊，取指數移動平均後樣本品質
會有可見的提升。
"""

from __future__ import annotations

import copy
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor, nn

from genlab.config import TrainConfig
from genlab.data import Split, iter_batches, steps_per_epoch
from genlab.utils import derive_seed, seed_everything


CHECKPOINT_DIR = Path("checkpoints")
# 訓練途中的取樣快照（V9）。§3.3 忽略 samples/，所以這些 PNG 不入版控；
# figures.py 之後把它們合成為一張圖。
SAMPLES_DIR = Path("samples")


# --------------------------------------------------------------------------------------
# EMA
# --------------------------------------------------------------------------------------


class EMA:
    """權重的指數移動平均：ema ← decay·ema + (1−decay)·new。

    decay = 0.999 對應約 1000 步的有效視窗。MNIST 的訓練是 18,720 步，
    所以平均涵蓋最後約 5% 的訓練軌跡（CIFAR-10 主資料集是 74,880 步，約 1.3%）——足以濾掉單步雜訊，又不會平均進
    早期尚未收斂的權重。
    """

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for ema_param, param in zip(self.shadow.parameters(), model.parameters()):
            ema_param.mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)
        # buffer（例如 BatchNorm 的統計量）直接複製：它們不是被梯度更新的量，
        # 對它們取移動平均會讓 EMA 模型的統計量落後於實際權重。
        for ema_buf, buf in zip(self.shadow.buffers(), model.buffers()):
            ema_buf.copy_(buf)

    def state_dict(self) -> dict:
        return self.shadow.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self.shadow.load_state_dict(state)


# --------------------------------------------------------------------------------------
# 訓練
# --------------------------------------------------------------------------------------


class LossCurve:
    """把逐步損失壓成每 `stride` 步一個均值（plan.md §4.5）。

    逐步損失在 MNIST 的預算下有 18,720 個點，直接畫是一團雜訊，而且進不了版控。每 100 步取一次均值
    得到 188 個點，收斂的形狀看得清楚，檔案也小到可以放進結果 JSON。

    做成可續跑的狀態，是因為中斷後續跑時前半段的逐步損失已經不在記憶體裡；
    只累積當次執行的話，曲線會從中間才開始，而那種缺陷在圖上看起來像是
    「這個種子收斂得特別快」。
    """

    def __init__(self, stride: int = 100) -> None:
        self.stride = stride
        self.sums: list[float] = []
        self.counts: list[int] = []

    def add(self, step: int, loss: float) -> None:
        # step 由 1 起算，所以第 1..stride 步落在第 0 個桶。
        bucket = (step - 1) // self.stride
        while len(self.sums) <= bucket:
            self.sums.append(0.0)
            self.counts.append(0)
        self.sums[bucket] += loss
        self.counts[bucket] += 1

    def values(self) -> list[float]:
        return [total / count for total, count in zip(self.sums, self.counts) if count]

    def state_dict(self) -> dict:
        return {"stride": self.stride, "sums": self.sums, "counts": self.counts}

    def load_state_dict(self, state: dict) -> None:
        self.stride = int(state["stride"])
        self.sums = list(state["sums"])
        self.counts = list(state["counts"])


@dataclass
class TrainState:
    """可續跑所需的全部狀態。"""

    step: int = 0
    epoch: int = 0
    total_seconds: float = 0.0
    peak_vram_bytes: int | None = None


LossFn = Callable[[nn.Module, Tensor, Tensor, torch.Generator], Tensor]


def data_generator_seed(model_name: str, train_seed: int) -> int:
    return derive_seed(f"data|{model_name}|s{train_seed}")


def noise_generator_seed(model_name: str, train_seed: int) -> int:
    return derive_seed(f"noise|{model_name}|s{train_seed}")


def run_snapshot(
    snapshot_fn: Callable[[nn.Module, int], None],
    ema_model: nn.Module,
    epoch: int,
    model: nn.Module,
) -> None:
    """呼叫 V9 的快照回呼，並保證它不會改變它所觀察的那次訓練。

    這三件事缺一不可（plan.md §4.5）：

    1. 全域 RNG 狀態前後存還。回呼理應只用自己的 generator，但只要有一次
       不小心用到全域 RNG，之後每一步的雜訊與標籤丟棄都會位移——訓練仍然會收斂，
       只是再也無法從種子重現，而 §4.5 的「全部由訓練種子決定」就安靜失效了。
       把護欄放在這裡而不是仰賴回呼守規矩，這件事才在結構上無法寫錯。
    2. 用 EMA 權重取樣（§4.5 規定取樣一律用 EMA），所以傳進去的是 `ema.shadow`。
    3. 回呼結束後把模型放回 train()：取樣過程可能把它切到 eval，
       而 dropout 與 BatchNorm 在兩個模式下的行為不同。

    計時的排除不在這裡做，而是靠呼叫點：快照發生在該 epoch 的碼錶停掉之後。
    """
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        snapshot_fn(ema_model, epoch)
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
        model.train()


def checkpoint_paths(model_name: str, train_seed: int) -> tuple[Path, Path]:
    """(每個 epoch 覆寫的續跑點, 預算跑完後才寫一次的最終檔)。"""
    return (
        CHECKPOINT_DIR / f"{model_name}_s{train_seed}_last.pt",
        CHECKPOINT_DIR / f"{model_name}_s{train_seed}.pt",
    )


def prepare_continuation(run_name: str, origin_run_name: str, train_seed: int) -> dict | None:
    """Phase 11 的預算探針（plan.md §4.5）：把 `origin` 的 `_last.pt` 複製成這次執行的續跑點。

    這次執行自己已經有 `_last.pt` 時什麼都不做、回 None（那是一般的中斷續跑，照 `--resume` 的語意）。
    否則 `origin` 必須已經跑完它的預算（最終 checkpoint 存在）：從一個半途的 `_last.pt` 接著訓練，
    得到的不是「同一個網路訓練得更久」，而是一條沒有人記錄過的軌跡。

    為什麼複製就等於同一個網路訓練得更久：訓練迴圈沒有依總步數而定的學習率排程或 warm-up，
    `_last.pt` 帶著模型、EMA、optimizer 與資料順序、雜訊兩個 generator 的狀態，`train()` 從它續跑時
    接著的是 origin 的那一條軌跡——變體自己的種子鍵只在建構時用到，隨即被 checkpoint 的狀態蓋掉。
    回傳的出處（origin、檔案、epoch、step）寫進訓練摘要的 `resumed_from`。
    """
    own_last, _ = checkpoint_paths(run_name, train_seed)
    if own_last.exists():
        return None
    provenance = continuation_provenance(origin_run_name, train_seed, run_name=run_name)
    import shutil

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(provenance["checkpoint"], own_last)
    return provenance


def continuation_provenance(origin_run_name: str, train_seed: int, *, run_name: str | None = None) -> dict:
    """預算探針的出處：`origin` 跑完預算之後的 `_last.pt`（origin、檔案、epoch、step、秒數）。

    與複製分開，是因為第一次接續就被中斷、之後以 `--resume` 接著跑的那一次，自己已經有 `_last.pt`（不再複製），
    也還沒有摘要可以沿用；`origin` 跑完之後它的 `_last.pt` 不再改變，出處從那裡重建，摘要的 `resumed_from` 才不會是空的。
    """
    origin_last, origin_final = checkpoint_paths(origin_run_name, train_seed)
    if not origin_final.exists() or not origin_last.exists():
        raise FileNotFoundError(
            f"{run_name or '預算探針'} 要從 {origin_run_name} 接著訓練，但 {origin_final} 或 {origin_last} 不存在；"
            f"請先跑完 {origin_run_name}"
        )
    payload = torch.load(origin_last, map_location="cpu", weights_only=False)
    return {
        "model": origin_run_name,
        "checkpoint": str(origin_last),
        "epoch": int(payload["epoch"]),
        "step": int(payload["step"]),
        "total_seconds": float(payload.get("total_seconds", 0.0)),
    }


def train(
    *,
    model_factory: Callable[[], nn.Module],
    model_name: str,
    train_seed: int,
    split: Split,
    loss_fn: LossFn,
    config: TrainConfig,
    device: torch.device | str,
    resume: bool = False,
    log_path: Path | None = None,
    extra_checkpoint_fields: dict | None = None,
    loss_curve_stride: int = 100,
    snapshot_epochs: tuple[int, ...] = (),
    snapshot_fn: Callable[[nn.Module, int], None] | None = None,
) -> dict:
    """跑完 §4.5 的訓練預算，回傳摘要。

    收的是**工廠函式**而不是已建好的模型：§4.5 要求初始化也由訓練種子決定，
    而模型若在外面就建好，播種發生在初始化之後，那個要求會安靜地失效——
    表現出來只是「同一個種子跑兩次，損失差了 1e-5」，很容易被當成浮點誤差。
    由本函式先播種再建構，這件事就在結構上無法寫錯。

    種子的分工：模型初始化用 `train_seed` 本身；資料順序與雜訊／時間步／標籤丟棄
    各自有一個由字串鍵推導的 generator。三者分開，是為了讓「換一個資料順序」
    不會連帶改變抽到的雜訊——否則要診斷某個模型為何不收斂時，變因無法分離。

    續跑時連 generator 的內部狀態一起還原，所以中斷後接續與一路跑完是同一條軌跡。
    """
    device = torch.device(device)
    last_path, final_path = checkpoint_paths(model_name, train_seed)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # 先播種再建構，初始化才真的由訓練種子決定。
    seed_everything(train_seed)
    model = model_factory().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, betas=config.betas, weight_decay=config.weight_decay
    )
    ema = EMA(model, config.ema_decay)

    data_gen = torch.Generator(device="cpu").manual_seed(data_generator_seed(model_name, train_seed))
    noise_gen = torch.Generator(device=device).manual_seed(noise_generator_seed(model_name, train_seed))

    curve = LossCurve(loss_curve_stride)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    state = TrainState()
    if resume and last_path.exists():
        # 讀到 CPU：`map_location=device` 在 CUDA 上會把資料 generator 的 ByteTensor 狀態也搬到 GPU，
        # `Generator.set_state` 只收 CPU 的 ByteTensor（CHANGELOG 2026-09-17-04）。模型與 EMA 的 `load_state_dict`
        # 會複製到參數所在的裝置，optimizer 的狀態也由 `load_state_dict` 搬到參數的裝置。
        payload = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"])
        ema.load_state_dict(payload["ema"])
        optimizer.load_state_dict(payload["optimizer"])
        state = TrainState(
            payload["step"],
            payload["epoch"],
            payload.get("total_seconds", 0.0),
            payload.get("peak_vram_bytes"),
        )
        if "loss_curve_state" in payload:
            curve.load_state_dict(payload["loss_curve_state"])
        data_gen.set_state(payload["data_generator_state"])
        noise_gen.set_state(payload["noise_generator_state"])
        print(f"從 {last_path} 續跑：epoch {state.epoch}、step {state.step}")

    per_epoch = steps_per_epoch(len(split), config.batch_size, config.drop_last)
    total_steps = per_epoch * config.epochs

    log_rows: list[tuple[int, int, float]] = []
    epoch_seconds: list[float] = []
    last_epoch_losses: list[float] = []

    model.train()
    for epoch in range(state.epoch, config.epochs):
        epoch_start = time.perf_counter()
        epoch_losses: list[float] = []

        for images, labels in iter_batches(
            split, config.batch_size, generator=data_gen, drop_last=config.drop_last
        ):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            loss = loss_fn(model, images, labels, noise_gen)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # 梯度裁剪：擴散損失偶爾會因為抽到極端時間步而出現很大的梯度，
            # 不裁剪的話單一個 batch 就足以把權重推離收斂區。
            # `None` 代表不裁（設定 E 的 VAE，§4.5）：它的損失是 784 個像素項的加總，
            # 裁到 1.0 會讓幾乎每一步都被裁，等於換了一個優化器。
            if config.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            ema.update(model)

            state.step += 1
            value = float(loss.detach())
            epoch_losses.append(value)
            curve.add(state.step, value)
            log_rows.append((epoch, state.step, value))

        state.epoch = epoch + 1
        elapsed = time.perf_counter() - epoch_start
        state.total_seconds += elapsed
        epoch_seconds.append(elapsed)
        last_epoch_losses = epoch_losses

        if device.type == "cuda":
            state.peak_vram_bytes = max(
                state.peak_vram_bytes or 0, int(torch.cuda.max_memory_allocated(device))
            )

        mean_loss = sum(epoch_losses) / max(len(epoch_losses), 1)
        # flush：訓練會跑數十分鐘，而 Python 在輸出不是終端機時會緩衝 stdout，
        # 導向檔案或背景執行時就完全看不到進度，也無從判斷是在跑還是卡住了。
        print(
            f"epoch {state.epoch}/{config.epochs}  loss {mean_loss:.5f}  {elapsed:.1f}s  step {state.step}",
            flush=True,
        )

        payload = {
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": state.step,
            "epoch": state.epoch,
            "total_seconds": state.total_seconds,
            "train_seed": train_seed,
            "data_generator_state": data_gen.get_state(),
            "noise_generator_state": noise_gen.get_state(),
            "loss_curve_state": curve.state_dict(),
            "peak_vram_bytes": state.peak_vram_bytes,
        }
        if extra_checkpoint_fields:
            payload.update(extra_checkpoint_fields)
        torch.save(payload, last_path)

        # V9 的訓練途中快照。位置就是它的計時排除機制：這一段在 `elapsed` 算完之後，
        # 所以不會進到 train_seconds——否則有快照的網路會顯得比沒有的慢，
        # 而 §4.7 第 5 項的訓練時間本來是要拿來比較四個軸向的。
        if snapshot_fn is not None and state.epoch in snapshot_epochs:
            run_snapshot(snapshot_fn, ema.shadow, state.epoch, model)

    # 預算跑完才寫最終檔。取樣與評估只讀這一個，所以它的存在本身就代表
    # 「這個網路已經跑完完整預算」。
    final_payload = {
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": state.step,
        "epoch": state.epoch,
        "total_seconds": state.total_seconds,
        "train_seed": train_seed,
    }
    if extra_checkpoint_fields:
        final_payload.update(extra_checkpoint_fields)
    torch.save(final_payload, final_path)

    if device.type == "cuda":
        peak = int(torch.cuda.max_memory_allocated(device))
        state.peak_vram_bytes = max(state.peak_vram_bytes or 0, peak)

    if log_path is not None and log_rows:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not log_path.exists()
        with log_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if write_header:
                writer.writerow(["epoch", "step", "loss"])
            writer.writerows(log_rows)

    return {
        "params": sum(p.numel() for p in model.parameters()),
        "steps": state.step,
        "expected_steps": total_steps,
        "steps_per_epoch": per_epoch,
        "epochs": state.epoch,
        "final_loss": last_epoch_losses[-1] if last_epoch_losses else None,
        "last_epoch_mean_loss": (
            sum(last_epoch_losses) / len(last_epoch_losses) if last_epoch_losses else None
        ),
        "total_seconds": state.total_seconds,
        "epoch_seconds": epoch_seconds,
        "loss_curve": curve.values(),
        "loss_curve_stride": curve.stride,
        "peak_vram_bytes": state.peak_vram_bytes,
        "snapshot_epochs": list(snapshot_epochs),
        "checkpoint": str(final_path),
    }


def load_ema_model(model: nn.Module, checkpoint: str | Path, device: torch.device | str) -> nn.Module:
    """把 checkpoint 裡的 EMA 權重載入模型，並切到 eval。

    §4.5 規定取樣與評估一律用 EMA 權重；集中在這裡載入，就不會有某個腳本
    不小心用了原始權重而讓某一列的數字與其他列不可比。
    """
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["ema"])
    return model.to(device).eval()


__all__ = [
    "CHECKPOINT_DIR",
    "EMA",
    "LossCurve",
    "SAMPLES_DIR",
    "TrainState",
    "checkpoint_paths",
    "continuation_provenance",
    "run_snapshot",
    "data_generator_seed",
    "load_ema_model",
    "noise_generator_seed",
    "prepare_continuation",
    "train",
]
