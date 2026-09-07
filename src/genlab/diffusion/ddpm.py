# DDPM：訓練損失與祖先取樣（plan.md §4.5、§4.6）。
"""基準模型的訓練目標與取樣器。

**訓練。** 隨機抽一個時間步 t 與一組雜訊 ε，用封閉式跳到 x_t，讓網路從 x_t 預測 ε，
損失是兩者的均方誤差。看似簡單，但它其實是變分下界在特定加權下的化簡形式——
DDPM 原文證明了，直接回歸 ε 並用等權重（而非理論上的加權）在實務上更好。

**取樣。** 從純雜訊出發，反覆做「預測 ε → 換算成 x̂_0 → 取後驗均值 → 加雜訊」，
一路走到 t = 0。t = 0 那一步不加雜訊（β̃_0 = 0 已經自動保證了這件事）。

取樣器不 clamp 自己的輸出（§4.6）：對潛空間取樣器來說輸出是潛碼而不是像素，
clamp 到 [-1, 1] 會截斷掉三成左右的座標。clamp 與 uint8 量化統一在 `generate.py`
對像素張量做一次。
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from genlab.diffusion.cfg import ConditionalModel, guided_prediction
from genlab.diffusion.schedule import NoiseSchedule


def ddpm_loss(
    model: ConditionalModel,
    x0: Tensor,
    labels: Tensor,
    schedule: NoiseSchedule,
    generator: torch.Generator,
) -> Tensor:
    """ε 預測的均方誤差損失。

    時間步與雜訊都由 `generator` 抽出，所以整個訓練過程（含資料順序與標籤丟棄）
    都由訓練種子決定（§2.3 第 3 條）。
    """
    t = schedule.sample_timesteps(x0.shape[0], generator, x0.device)
    noise = torch.randn(x0.shape, generator=generator, device=x0.device, dtype=x0.dtype)
    x_t = schedule.q_sample(x0, t, noise)
    predicted = model(x_t, t, labels)
    return torch.nn.functional.mse_loss(predicted, noise)


@torch.no_grad()
def ancestral_sample(
    model: ConditionalModel,
    schedule: NoiseSchedule,
    shape: tuple[int, ...],
    labels: Tensor,
    *,
    w: float,
    generator: torch.Generator,
    device: torch.device | str,
    x_init: Tensor | None = None,
    on_step: Callable[[int, Tensor], None] | None = None,
) -> Tensor:
    """DDPM 的反向過程，走完全部 T 步。

    `shape` 必須由呼叫端明確給定：取樣器不知道自己在像素還是潛空間，
    因此無法自行推斷要抽多大的雜訊（§4.6）。
    """
    n = labels.shape[0]
    x = (
        torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
        if x_init is None
        else x_init.to(device)
    )
    if x.shape[0] != n:
        raise ValueError(f"標籤數 {n} 與初始張量的批次 {x.shape[0]} 不符")

    for step in reversed(range(schedule.num_timesteps)):
        t = torch.full((n,), step, device=device, dtype=torch.int64)
        eps = guided_prediction(model, x, t, labels, w)
        x0_hat = schedule.predict_x0_from_eps(x, t, eps)
        mean, variance = schedule.posterior(x0_hat, x, t)
        if step > 0:
            noise = torch.randn(x.shape, generator=generator, device=device, dtype=x.dtype)
            x = mean + variance.sqrt() * noise
        else:
            # β̃_0 = 0，所以最後一步本來就沒有雜訊；這裡明寫出來讓意圖清楚。
            x = mean
        if on_step is not None:
            # V6 的軌跡圖靠這個鉤子取快照，才不必為了畫圖再抄一份取樣迴圈。
            on_step(step, x)

    return x


__all__ = ["ancestral_sample", "ddpm_loss"]
