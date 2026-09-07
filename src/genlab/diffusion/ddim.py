# DDIM：確定性取樣器與它的時間步子序列（plan.md §4.6，軸向 A）。
"""用更少的步數取樣，權重完全沿用基準 DDPM（plan.md §1.2 軸向 A）。

DDPM 的反向過程是一條馬可夫鏈，每一步都必須走，所以 T = 1000 就是 1000 次前向。
DDIM 的觀察是：訓練目標只約束了邊際分布 q(x_t | x_0)，並沒有唯一決定反向過程。
於是可以另外構造一族**非馬可夫**的前向過程，它們的邊際與 DDPM 完全相同、
因此可以直接沿用同一組權重，但反向過程允許在時間步的**任意子序列**上跳著走。

更新式（Song et al. 式 12）：

    x̂_0 = (x_t − √(1−ᾱ_t)·ε̂) / √ᾱ_t
    σ_t = η · √((1−ᾱ_prev)/(1−ᾱ_t)) · √(1 − ᾱ_t/ᾱ_prev)
    x_prev = √ᾱ_prev·x̂_0 + √(1−ᾱ_prev−σ_t²)·ε̂ + σ_t·z

三項的意思分別是「指向 x̂_0」、「重新指回雜訊方向的分量」與「新抽的雜訊」。
η 調的就是最後一項：η = 1 且走完整序列時，這條更新式**恰好化簡回** DDPM 的祖先取樣
（σ_t = √β̃_t，均值也相同），這正是 §5 Phase 1F 拿來當正確性測試的那個恆等式；
η = 0 則讓第三項消失，取樣變成確定性的——同一個 x_T 永遠對應同一張影像，
這也是內插圖（V10）唯一能成立的前提。

協定只用 η = 0（§8 明列 η > 0 不進協定，參數存在只為了上面那個恆等式測試）。
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from genlab.diffusion.cfg import ConditionalModel, guided_prediction
from genlab.diffusion.schedule import NoiseSchedule


def ddim_timesteps(num_timesteps: int, steps: int) -> list[int]:
    """回傳遞減的時間步子序列（§4.6）。

    在 0…T−1 上取 `steps` 個等距點、四捨五入、去重、由大到小排。去重是必要的：
    steps 接近 T 時等距點會撞在一起，留著重複的 t 會讓那一步的 ᾱ_prev = ᾱ_t，
    σ 的式子裡出現 1 − ᾱ_t/ᾱ_prev = 0，整步變成沒有作用的空轉。

    序列必定以 T−1 開頭、以 0 結尾；最後一步的 ᾱ_prev 由呼叫端補成 1
    （見 `ddim_sample`），也就是最後一步直接落到完全去噪的 x_0。
    """
    if steps < 1:
        raise ValueError(f"步數必須為正，收到 {steps}")
    if steps > num_timesteps:
        raise ValueError(f"步數 {steps} 不能超過 T = {num_timesteps}")

    points = torch.linspace(0, num_timesteps - 1, steps, dtype=torch.float64)
    unique = sorted({int(round(float(p))) for p in points}, reverse=True)
    return unique


def ddim_coefficients(
    alpha_t: Tensor, alpha_prev: Tensor, eta: float
) -> tuple[Tensor, Tensor, Tensor]:
    """回傳一步 DDIM 更新的三個係數 (√ᾱ_prev, √(1−ᾱ_prev−σ²), σ)。

    抽成獨立函式是為了讓 §5 Phase 1F 的恆等式測試能直接比對係數本身：
    η = 1 且 ᾱ_prev = ᾱ_{t−1} 時 σ 必須等於 √β̃_t、均值必須等於 DDPM 的後驗均值。
    那個恆等式是「DDIM 沿用 DDPM 權重」這件事唯一的正確性依據，
    如果只測最終影像，係數寫錯但形狀對的版本會安靜地通過。

    全程 float64：η = 1 時 (1 − ᾱ_t/ᾱ_prev) 是兩個接近 1 的數相減，
    在 float32 下會失去測試需要的精度。
    """
    a_t = alpha_t.to(torch.float64)
    a_prev = alpha_prev.to(torch.float64)
    sigma = eta * torch.sqrt((1.0 - a_prev) / (1.0 - a_t)) * torch.sqrt(1.0 - a_t / a_prev)
    # 1 − ᾱ_prev − σ² 在 η = 1、t = 0 時剛好是 0，浮點誤差可能讓它變成極小的負數。
    direction = torch.sqrt((1.0 - a_prev - sigma**2).clamp_min(0.0))
    return a_prev.sqrt(), direction, sigma


@torch.no_grad()
def ddim_sample(
    model: ConditionalModel,
    schedule: NoiseSchedule,
    shape: tuple[int, ...],
    labels: Tensor,
    *,
    steps: int,
    w: float,
    generator: torch.Generator,
    device: torch.device | str,
    eta: float = 0.0,
    x_init: Tensor | None = None,
    on_step: Callable[[int, Tensor], None] | None = None,
) -> Tensor:
    """在 `steps` 個時間步上做 DDIM 反向過程。

    介面與 `ancestral_sample` 一致：`shape` 由呼叫端給定，因為取樣器不知道自己
    在像素還是潛空間（§4.6）；輸出不 clamp，量化統一在 `generate.py` 做一次。
    """
    n = labels.shape[0]
    x = (
        torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
        if x_init is None
        else x_init.to(device)
    )
    if x.shape[0] != n:
        raise ValueError(f"標籤數 {n} 與初始張量的批次 {x.shape[0]} 不符")

    sequence = ddim_timesteps(schedule.num_timesteps, steps)
    alphas_cumprod = schedule.alphas_cumprod.to(device)

    for index, step in enumerate(sequence):
        t = torch.full((n,), step, device=device, dtype=torch.int64)
        alpha_t = alphas_cumprod[step]
        # 最後一步沒有下一個時間步，ᾱ_prev 補成 1：那一步直接落到 x_0（§4.6）。
        alpha_prev = alphas_cumprod[sequence[index + 1]] if index + 1 < len(sequence) else (
            torch.ones((), device=device, dtype=alphas_cumprod.dtype)
        )

        eps = guided_prediction(model, x, t, labels, w)
        x0_hat = schedule.predict_x0_from_eps(x, t, eps)

        prev_sqrt, direction_coef, sigma = ddim_coefficients(alpha_t, alpha_prev, eta)
        x = prev_sqrt.to(x.dtype) * x0_hat + direction_coef.to(x.dtype) * eps
        if eta > 0.0 and index + 1 < len(sequence):
            noise = torch.randn(x.shape, generator=generator, device=device, dtype=x.dtype)
            x = x + sigma.to(x.dtype) * noise
        if on_step is not None:
            # V6 的軌跡圖靠這個鉤子取快照，才不必為了畫圖再抄一份取樣迴圈。
            on_step(step, x)

    return x


__all__ = ["ddim_coefficients", "ddim_sample", "ddim_timesteps"]
