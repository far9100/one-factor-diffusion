# Flow Matching：線性路徑的速度回歸與 Euler 積分（plan.md §4.6，軸向 B）。
"""同一個 U-Net、同一份資料，換掉的只有「網路被要求預測什麼」與「怎麼從雜訊走到影像」。

**訓練。** 在雜訊 x_0 ~ N(0, I) 與資料 x_1 之間拉一條直線

    x_t = (1 − t)·x_0 + t·x_1,   t ~ U[0, 1)

這條路徑的速度是常數 u = x_1 − x_0，網路就直接回歸它：損失 ‖v_θ(x_t, t, y) − u‖²。
和 DDPM 的差別在於**沒有雜訊排程**——沒有 β、沒有 ᾱ、沒有後驗變異數。時間是連續的
[0, 1) 而不是 0…T−1 的整數格點，路徑是直線而不是由排程隱含的曲線。

**取樣。** 訓練好的 v_θ 是一個 ODE 的向量場，取樣就是把它從 t = 0 積分到 t = 1：

    x ← x + (1/N)·v̂(x, t, y, w),   t = 0, 1/N, …, (N−1)/N

一階顯式 Euler。N 就是步數，也就是網路前向的次數（乘上 guidance 的 2 倍）。

**這個軸向為什麼要小心詮釋。** §1.2 說得很清楚：目標函數、它導出的機率路徑、
以及一階積分器**是一起換掉的**。所以 Euler-10 對 DDIM-10 的差距不能只歸給
「Flow Matching 這個目標比較好」——同樣的差距也可能來自「直線路徑比較好積」
或「Euler 對這條路徑比較合適」。F2 的 caption 必須把這句話帶著。

**時間的輸入尺度。** 網路的正弦嵌入是為 0…T−1 這種量級設計的，直接餵 t ∈ [0, 1)
會讓全部頻率分量都擠在週期的最開頭、彼此幾乎分不開。§4.6 因此規定送進嵌入的是
`t · 1000`。這個 1000 是寫死的常數，**不是** `schedule.num_timesteps`——
Flow Matching 根本沒有排程，這裡不該有任何東西跟著 T 走（smoke profile 的 T = 50
也不影響它）。

**二階積分器（Phase 17）。** `heun_sample` 在同一個向量場、同一組均勻的時間格點上把 Euler 換成 Heun：
每一步在兩端各取一次速度再取平均，所以 N 步是 2N 次網路呼叫，與 Euler 的 2N 步等量。它只拿掉 §1.2 那三件
「一起換掉的事」裡的積分階數；目標、路徑與均勻格點仍然綁在一起。Heun 最後一步的修正落在 t = 1，在那裡會留下雜訊
（見 `heun_sample` 的說明）；`midpoint_sample` 是 plan.md §4.6 寫明的備案，第二次取速度在每一步的中間，不碰 t = 1。
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from genlab.diffusion.cfg import ConditionalModel, guided_prediction


# 送進正弦嵌入之前，t ∈ [0, 1) 乘上的倍率（§4.6）。見模組說明。
TIME_SCALE = 1000.0


def flow_loss(
    model: ConditionalModel,
    x1: Tensor,
    labels: Tensor,
    generator: torch.Generator,
) -> Tensor:
    """線性路徑上的速度回歸損失（§4.6）。

    簽章比 `ddpm_loss` 少一個 `schedule`：Flow Matching 沒有雜訊排程，
    多收一個用不到的參數只會讓人以為它有。呼叫端（`scripts/train.py`）
    把兩者都包成同一個閉包形狀，所以訓練迴圈仍然一行都不用改。

    t 是**逐樣本**抽的而不是整批共用一個：整批共用的話，一個 batch 的梯度全部來自
    路徑上的同一個位置，網路在該步只看得到那一個時間切片。

    x_0 與 t 都由 `generator` 抽出，訓練因此完全由訓練種子決定（§2.3 第 3 條）。
    """
    n = x1.shape[0]
    x0 = torch.randn(x1.shape, generator=generator, device=x1.device, dtype=x1.dtype)
    t = torch.rand(n, generator=generator, device=x1.device, dtype=x1.dtype)
    # 廣播成 (N, 1, 1, …)：t 是逐樣本的純量，要乘到整張影像上。
    t_broadcast = t.view(n, *([1] * (x1.dim() - 1)))

    x_t = (1.0 - t_broadcast) * x0 + t_broadcast * x1
    target = x1 - x0
    predicted = model(x_t, t * TIME_SCALE, labels)
    return torch.nn.functional.mse_loss(predicted, target)


@torch.no_grad()
def euler_sample(
    model: ConditionalModel,
    shape: tuple[int, ...],
    labels: Tensor,
    *,
    steps: int,
    w: float,
    generator: torch.Generator,
    device: torch.device | str,
    x_init: Tensor | None = None,
    on_step: Callable[[int, Tensor], None] | None = None,
) -> Tensor:
    """從 t = 0（雜訊）Euler 積分到 t = 1（影像），共 `steps` 步（§4.6）。

    介面刻意與 `ancestral_sample`／`ddim_sample` 對齊——`shape` 由呼叫端給定、
    輸出不 clamp、可選 `x_init` 與 `on_step`——只差在沒有 `schedule` 參數。
    因此 `generate.py` 那條「clamp 與量化只對像素做一次」的路徑完全共用。

    `x_init` 在這裡是 **x_0（雜訊那一端）**，不是 DDIM 的 x_T。兩者都是同一個
    高斯抽樣，只是位在路徑的相反兩端；V5 與 V10 共用同一個張量正是靠這件事，
    caption 也必須把它講明白。

    `on_step(k, x)` 的 k 是**已完成的步數**，所以 x 位在 t = k/steps；
    最後一次呼叫是 (steps, 最終結果)。這與 DDPM／DDIM 把擴散時間步傳出去不同，
    因為 Flow Matching 的時間是連續的，沒有一個整數時間步可以傳。
    """
    if steps < 1:
        raise ValueError(f"步數必須為正，收到 {steps}")

    n = labels.shape[0]
    x = (
        torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
        if x_init is None
        else x_init.to(device)
    )
    if x.shape[0] != n:
        raise ValueError(f"標籤數 {n} 與初始張量的批次 {x.shape[0]} 不符")

    dt = 1.0 / steps
    for index in range(steps):
        # t = 0, 1/N, …, (N−1)/N：Euler 在每一步的**起點**取速度。
        t = torch.full((n,), index * dt * TIME_SCALE, device=device, dtype=x.dtype)
        velocity = guided_prediction(model, x, t, labels, w)
        x = x + dt * velocity
        if on_step is not None:
            on_step(index + 1, x)

    return x


@torch.no_grad()
def heun_sample(
    model: ConditionalModel,
    shape: tuple[int, ...],
    labels: Tensor,
    *,
    steps: int,
    w: float,
    generator: torch.Generator,
    device: torch.device | str,
    x_init: Tensor | None = None,
    on_step: Callable[[int, Tensor], None] | None = None,
) -> Tensor:
    """從 t = 0 到 t = 1 的 Heun 積分（二階），共 `steps` 步、每步呼叫網路兩次（§4.6，Phase 17）。

    介面與 `euler_sample` 完全相同，`x_init` 與 `on_step(k, x)` 的意思也相同。每一步：

        v₀ = v̂(x, t_k),   x̃ = x + h·v₀,   v₁ = v̂(x̃, t_k + h),   x ← x + (h/2)·(v₀ + v₁),   h = 1/N

    **最後一步也做修正**，所以最後一次取速度在 t = 1，也就是訓練區間 [0, 1) 的閉端；這樣 N 步才恰好是 2N 次呼叫，
    可以與 Euler 的 2N 步對齊。**這個選擇有代價，而且當初的理由是錯的**（CHANGELOG 2026-10-06-02）：t = 1 的邊際速度雖然
    有界（x_0 與 x_1 獨立，它就是 x 本身），但沿著路徑速度場是 v = (D(x, t) − x)/(1 − t)，對 x 的依賴隨 1/(1 − t) 變硬，
    與 Karras 等人的 dx/dσ = (x − D)/σ 在 σ = 0 是同一回事——他們因此省掉最後一步的修正。最後一步的預測點已經是去噪後的影像，
    網路在那裡回傳的接近 x，而不是軌跡的斜率 x_1 − x_0；兩者取平均，最後的影像裡就留下一部分初始雜訊，大小與步長成正比。
    步數多的時候看不出來，步數少的時候這一項蓋過積分階數帶來的好處。plan.md §4.6 的備案是顯式中點法（不碰 t = 1）。

    `generator` 只用來抽 x_0：Heun 與 Euler 在同一個種子下從同一批雜訊出發，兩者的差只來自積分器。
    """
    if steps < 1:
        raise ValueError(f"步數必須為正，收到 {steps}")

    n = labels.shape[0]
    x = (
        torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
        if x_init is None
        else x_init.to(device)
    )
    if x.shape[0] != n:
        raise ValueError(f"標籤數 {n} 與初始張量的批次 {x.shape[0]} 不符")

    dt = 1.0 / steps
    for index in range(steps):
        # 這一步的兩端：t_k 與 t_k + h。最後一步的右端用 1.0 而不是 steps·dt，免得浮點誤差讓它落在 1 的另一邊。
        t_start = torch.full((n,), index * dt * TIME_SCALE, device=device, dtype=x.dtype)
        right = 1.0 if index + 1 == steps else (index + 1) * dt
        t_end = torch.full((n,), right * TIME_SCALE, device=device, dtype=x.dtype)
        v_start = guided_prediction(model, x, t_start, labels, w)
        v_end = guided_prediction(model, x + dt * v_start, t_end, labels, w)
        x = x + (0.5 * dt) * (v_start + v_end)
        if on_step is not None:
            on_step(index + 1, x)

    return x


@torch.no_grad()
def midpoint_sample(
    model: ConditionalModel,
    shape: tuple[int, ...],
    labels: Tensor,
    *,
    steps: int,
    w: float,
    generator: torch.Generator,
    device: torch.device | str,
    x_init: Tensor | None = None,
    on_step: Callable[[int, Tensor], None] | None = None,
) -> Tensor:
    """從 t = 0 到 t = 1 的顯式中點法（二階），共 `steps` 步、每步呼叫網路兩次（§4.6，Phase 17 的備案）。

    介面與 `euler_sample`、`heun_sample` 相同。每一步：

        v₀ = v̂(x, t_k),   x_mid = x + (h/2)·v₀,   x ← x + h·v̂(x_mid, t_k + h/2),   h = 1/N

    第二次取速度在這一步的中間，所以最大的 t 是 1 − h/2：**永遠不在 t = 1 取速度**。這是它與 Heun 的差別所在——
    速度場 (D(x, t) − x)/(1 − t) 在 t → 1 變硬，Heun 最後一步的修正落在那裡，會在影像裡留下與步長成正比的初始雜訊；
    中點法對「殘留雜訊線性衰減」這個模型是精確的（與 Euler 一樣恰好落在去噪後的影像上），同時保有二階的精度。
    N 步同樣是 2N 次呼叫，與 Euler 的 2N 步等量。`generator` 只用來抽 x_0。
    """
    if steps < 1:
        raise ValueError(f"步數必須為正，收到 {steps}")

    n = labels.shape[0]
    x = (
        torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
        if x_init is None
        else x_init.to(device)
    )
    if x.shape[0] != n:
        raise ValueError(f"標籤數 {n} 與初始張量的批次 {x.shape[0]} 不符")

    dt = 1.0 / steps
    for index in range(steps):
        t_start = torch.full((n,), index * dt * TIME_SCALE, device=device, dtype=x.dtype)
        t_middle = torch.full((n,), (index + 0.5) * dt * TIME_SCALE, device=device, dtype=x.dtype)
        v_start = guided_prediction(model, x, t_start, labels, w)
        x = x + dt * guided_prediction(model, x + (0.5 * dt) * v_start, t_middle, labels, w)
        if on_step is not None:
            on_step(index + 1, x)

    return x


__all__ = ["TIME_SCALE", "euler_sample", "flow_loss", "heun_sample", "midpoint_sample"]
