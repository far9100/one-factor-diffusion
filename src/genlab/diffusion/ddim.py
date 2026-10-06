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

**Phase 18：同一個家族裡的二階取樣器（§4.6）。** 把狀態寫成 u = x/√ᾱ、雜訊水準寫成 s = √(1−ᾱ)/√ᾱ，
η = 0 的更新式就是 u ← u + (s′ − s)·ε̂：DDIM 是 du/ds = ε̂ 的 Euler 法。Flow Matching 的線性路徑令 u = x/t、
s = (1 − t)/t 之後滿足同一條方程，所以它的 Euler 與 DDIM 是同一個一階更新，兩者只差「哪個網路」與「在哪些訊雜比上
呼叫它」。這裡加三樣東西：

- `ddim_sample(timesteps=…)`：DDIM 走指定的時間步子序列；`flow_grid_timesteps` 給的是 Flow Matching 均勻時間格點
  對應的那一組（取樣器 `ddimflow`）。
- `ddim_midpoint_sample(grid="ddim")`：(u, s) 裡的顯式中點法（`ddimmid`）。N 步涵蓋 DDIM-2N 的移動、兩兩一組。
- `ddim_midpoint_sample(grid="flow")`：同一組 flow 格點上、以 flow 時間為積分變數的中點法（`midflow`）。

**路徑的終點。** 靠近 s = 0 時向量場是 (u − D)/s（D 是去噪後的影像），對 u 的依賴隨 1/s 變硬，而且網路在那裡
認不出剩下的那一點雜訊。第二次取值若放在那裡（DDIM-2N 的奇數格點最後一個是 t = 0，或 log-SNR 的中點），最後的影像
就留下雜訊——與 Flow Matching 的 Heun 在 t = 1 的缺陷是同一回事（CHANGELOG 2026-10-06-02、-12）。所以節點放在
積分變數的中點：最後一步直接走到 ᾱ = 1，節點的雜訊是那一步起點的一半左右。網路只在整數時間步上被呼叫；
節點取最近的整數時間步，偏離中點的那一點由一般二階兩階段公式的權重吸收。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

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
    timesteps: Sequence[int] | None = None,
) -> Tensor:
    """在 `steps` 個時間步上做 DDIM 反向過程。

    介面與 `ancestral_sample` 一致：`shape` 由呼叫端給定，因為取樣器不知道自己
    在像素還是潛空間（§4.6）；輸出不 clamp，量化統一在 `generate.py` 做一次。

    `timesteps`（Phase 18）：不給時走 `ddim_timesteps` 的均勻子序列，行為與之前逐位元相同；給了就照它走
    （嚴格遞減、長度等於 `steps`），取樣器 `ddimflow` 用它走 `flow_grid_timesteps` 的那一組。
    """
    n = labels.shape[0]
    x = (
        torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
        if x_init is None
        else x_init.to(device)
    )
    if x.shape[0] != n:
        raise ValueError(f"標籤數 {n} 與初始張量的批次 {x.shape[0]} 不符")

    if timesteps is None:
        sequence = ddim_timesteps(schedule.num_timesteps, steps)
    else:
        sequence = _checked_sequence(timesteps, schedule.num_timesteps)
        if len(sequence) != steps:
            raise ValueError(f"給了 {len(sequence)} 個時間步，但步數是 {steps}")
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


def _checked_sequence(timesteps: Sequence[int], num_timesteps: int) -> list[int]:
    """指定的時間步子序列：整數、落在 0…T−1、嚴格遞減。"""
    sequence = [int(t) for t in timesteps]
    if not sequence:
        raise ValueError("時間步子序列不能是空的")
    if any(t < 0 or t >= num_timesteps for t in sequence):
        raise ValueError(f"時間步必須落在 0…{num_timesteps - 1}，收到 {sequence}")
    if any(later >= earlier for earlier, later in zip(sequence, sequence[1:])):
        raise ValueError(f"時間步必須嚴格遞減，收到 {sequence}")
    return sequence


# --------------------------------------------------------------------------------------
# Phase 18：flow 格點與二階的中點法（plan.md §4.6）
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NoiseLevel:
    """一個雜訊水準：狀態是 x = alpha·x_0 + sigma·ε。

    DDPM 的時間步 t 是 (√ᾱ_t, √(1−ᾱ_t))；Flow Matching 的時間 τ 是 (τ, 1 − τ)。兩個量由它導出：
    `ratio` 是 s = sigma/alpha（DDIM 在 (x/alpha, s) 裡是 Euler），`flow_time` 是訊雜比相同的 Flow Matching 時間
    alpha/(alpha + sigma)。alpha² + sigma² 不必等於 1，所以測試可以直接餵 (τ, 1 − τ) 這種理想化的排程。
    """

    alpha: float
    sigma: float

    @property
    def ratio(self) -> float:
        return self.sigma / self.alpha

    @property
    def flow_time(self) -> float:
        return self.alpha / (self.alpha + self.sigma)


# 完全去噪的那一端：ᾱ = 1，也就是 s = 0、flow 時間 1。每個取樣器的最後一步都走到這裡。
CLEAN = NoiseLevel(1.0, 0.0)

# 中點法的積分變數：`ratio` 是 s（DDIM 自己的變數），`flow` 是 Flow Matching 的時間。
MIDPOINT_VARIABLES = ("ratio", "flow")
MIDPOINT_GRIDS = {"ddim": "ratio", "flow": "flow"}


def noise_levels(schedule: NoiseSchedule) -> list[NoiseLevel]:
    """每個時間步的雜訊水準，float64；與 `ddim_sample` 讀的是同一個 `alphas_cumprod`。"""
    abar = schedule.alphas_cumprod.detach().to(device="cpu", dtype=torch.float64)
    return [NoiseLevel(float(a.sqrt()), float((1.0 - a).sqrt())) for a in abar]


def _nearest(values: Sequence[float], target: float, candidates: range) -> int:
    """`candidates` 裡 `values` 最接近 `target` 的時間步；平手取較大的時間步，結果因此唯一。"""
    if len(candidates) == 0:
        raise ValueError("這一步的兩端之間沒有整數時間步可以取值；步數對這個 T 來說太多了")
    return min(candidates, key=lambda t: (abs(values[t] - target), -t))


def flow_grid_timesteps(schedule: NoiseSchedule, steps: int) -> list[int]:
    """Flow Matching 的均勻時間格點對應到的時間步子序列（§4.6 的 flow 格點），遞減、共 `steps` 個。

    Flow Matching 從 τ = 0 走到 1、每步 1/N。時間步 t 的 flow 時間是 τ(t) = √ᾱ_t/(√ᾱ_t + √(1−ᾱ_t))；
    最吵的時間步 T−1 不是 τ = 0 而是 τ(T−1)（協定的排程下約 0.006），所以格點取
    τ(T−1) + (1 − τ(T−1))·k/N、k = 0…N−1 各自最近的時間步，最後一步走到 ᾱ = 1。
    每一個都嚴格小於前一個：步數多到兩個格點撞在同一個時間步上時直接報錯，而不是安靜地少走一步。
    """
    if steps < 1:
        raise ValueError(f"步數必須為正，收到 {steps}")
    times = [level.flow_time for level in noise_levels(schedule)]
    start = schedule.num_timesteps - 1
    sequence = [start]
    for k in range(1, steps):
        target = times[start] + (1.0 - times[start]) * k / steps
        sequence.append(_nearest(times, target, range(0, sequence[-1])))
    return sequence


def ddim_move(x: Tensor, eps: Tensor, start: NoiseLevel, end: NoiseLevel) -> Tensor:
    """η = 0 的 DDIM 更新，由一個雜訊水準走到另一個：x̂_0 = (x − σ·ε̂)/α，x′ = α′·x̂_0 + σ′·ε̂。

    在 (x/α, s) 裡這就是 Euler 的一步；中點法用它走到節點。
    """
    return (end.alpha / start.alpha) * x + (end.sigma - end.alpha * start.ratio) * eps


def second_order_weights(c: float) -> tuple[float, float]:
    """節點在這一步的 c 處（0 < c < 1）時，兩個斜率的權重 (1 − 1/(2c), 1/(2c))。

    c = 1/2 是中點法的 (0, 1)。節點取整數時間步之後 c 不會恰好是 1/2；用這組權重，方法仍然是二階的，
    而沿用 (0, 1) 就只剩一階。
    """
    if not 0.0 < c < 1.0:
        raise ValueError(f"節點必須嚴格落在這一步的兩端之間，收到 c = {c}")
    late = 1.0 / (2.0 * c)
    return 1.0 - late, late


def midpoint_update(
    x: Tensor, x_node: Tensor, eps_start: Tensor, eps_node: Tensor,
    start: NoiseLevel, node: NoiseLevel, end: NoiseLevel, variable: str,
) -> Tensor:
    """一般二階兩階段公式的最後一行：由起點的狀態與兩個 ε̂ 算出終點的狀態。

    `ratio`：u = x/α，u′ = u + (s′ − s)·(b₁·ε̂_a + b₂·ε̂_m)。
    `flow`：x_F = x/(α + σ)、v = (x_F − ε̂)/τ，x_F′ = x_F + (τ′ − τ)·(b₁·v_a + b₂·v_m)——這就是 Flow Matching 的
    中點法，只是速度由 ε 的預測換算而來。兩者的節點都是由起點走一步 DDIM 得到的（`x_node`）。
    """
    if variable == "ratio":
        first, second = second_order_weights((start.ratio - node.ratio) / (start.ratio - end.ratio))
        slope = first * eps_start + second * eps_node
        return (end.alpha / start.alpha) * x + end.alpha * (end.ratio - start.ratio) * slope
    if variable == "flow":
        t_start, t_node, t_end = start.flow_time, node.flow_time, end.flow_time
        first, second = second_order_weights((t_node - t_start) / (t_end - t_start))
        flow_start = x / (start.alpha + start.sigma)
        flow_node = x_node / (node.alpha + node.sigma)
        velocity = first * ((flow_start - eps_start) / t_start) + second * ((flow_node - eps_node) / t_node)
        return (flow_start + (t_end - t_start) * velocity) * (end.alpha + end.sigma)
    raise ValueError(f"未知的積分變數 {variable!r}；可用的是 {MIDPOINT_VARIABLES}")


def midpoint_integrate(
    predict: Callable[[Tensor, object], Tensor],
    x: Tensor,
    plan: Sequence[tuple[object, NoiseLevel, object, NoiseLevel, NoiseLevel]],
    variable: str,
    on_step: Callable[[object, Tensor], None] | None = None,
) -> Tensor:
    """中點法的核心：`plan` 的每一列是 (起點的鍵, 起點, 節點的鍵, 節點, 終點)，`predict(x, 鍵)` 回傳 ε̂。

    它不知道排程也不知道時間步：`ddim_midpoint_sample` 給它整數時間步當鍵，測試給它理想化的雜訊水準，
    所以「在均勻的 Flow Matching 時間上與 `flow.midpoint_sample` 相同」這類恆等式可以直接對它測。
    每一步呼叫 `predict` 兩次。
    """
    for start_key, start, node_key, node, end in plan:
        eps_start = predict(x, start_key)
        x_node = ddim_move(x, eps_start, start, node)
        eps_node = predict(x_node, node_key)
        x = midpoint_update(x, x_node, eps_start, eps_node, start, node, end, variable)
        if on_step is not None:
            on_step(start_key, x)
    return x


def midpoint_plan(schedule: NoiseSchedule, steps: int, grid: str) -> list[tuple[int, NoiseLevel, int, NoiseLevel, NoiseLevel]]:
    """`ddim_midpoint_sample` 每一步的 (起點時間步, 起點, 節點時間步, 節點, 終點)。

    `grid = "ddim"`：起點是 DDIM-2N 序列的偶數項，一步涵蓋那個序列的兩個移動，最後一步由倒數第二項直接走到 ᾱ = 1；
    節點是嚴格落在這一步裡、s 最接近中點的時間步。`grid = "flow"`：起點是 `flow_grid_timesteps`，節點是 flow 時間
    最接近中點的時間步。兩種的節點都在這一步的中間，最後一步的節點因此帶著起點一半左右的雜訊，不在低雜訊端。
    """
    if grid not in MIDPOINT_GRIDS:
        raise ValueError(f"未知的格點 {grid!r}；可用的是 {tuple(MIDPOINT_GRIDS)}")
    if steps < 1:
        raise ValueError(f"步數必須為正，收到 {steps}")
    total = schedule.num_timesteps
    levels = noise_levels(schedule)
    if grid == "ddim":
        if 2 * steps >= total:
            # 2N = T 時序列就是每一個時間步，節點只能是唯一夾在中間的那一個，最後一步的節點是 t = 0；直接拒絕。
            raise ValueError(f"步數 {steps} 太多：中點法要 2N < T = {total}，每一步裡才有時間步可以當節點")
        sequence = ddim_timesteps(total, 2 * steps)
        if len(sequence) != 2 * steps:
            raise ValueError(f"步數 {steps} 太多：T = {total} 取不出 {2 * steps} 個相異的時間步")
        starts = sequence[0::2]
        values = [level.ratio for level in levels]
        clean_value = CLEAN.ratio
    else:
        starts = flow_grid_timesteps(schedule, steps)
        values = [level.flow_time for level in levels]
        clean_value = CLEAN.flow_time
    plan = []
    for index, start in enumerate(starts):
        last = index + 1 == len(starts)
        end_value = clean_value if last else values[starts[index + 1]]
        inside = range(0 if last else starts[index + 1] + 1, start)
        node = _nearest(values, 0.5 * (values[start] + end_value), inside)
        plan.append((start, levels[start], node, levels[node], CLEAN if last else levels[starts[index + 1]]))
    return plan


@torch.no_grad()
def ddim_midpoint_sample(
    model: ConditionalModel,
    schedule: NoiseSchedule,
    shape: tuple[int, ...],
    labels: Tensor,
    *,
    steps: int,
    w: float,
    generator: torch.Generator,
    device: torch.device | str,
    grid: str = "ddim",
    x_init: Tensor | None = None,
    on_step: Callable[[int, Tensor], None] | None = None,
) -> Tensor:
    """ε 模型的顯式中點法（二階），共 `steps` 步、每步呼叫網路兩次（§4.6，Phase 18）。

    介面與 `ddim_sample` 相同（沒有 η：它是確定性的）。`grid = "ddim"` 是取樣器 `ddimmid`，`grid = "flow"` 是
    `midflow`；兩者的 N 步都是 2N 次呼叫，與 DDIM 的 2N 步等量，而且全部落在整數時間步上。
    `generator` 只用來抽初始雜訊：同一個種子下它與 DDIM 從同一批雜訊出發，兩者的差只來自取樣器。
    `on_step(t, x)` 的 t 是剛走完的那一步的起點時間步。
    """
    n = labels.shape[0]
    x = (
        torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
        if x_init is None
        else x_init.to(device)
    )
    if x.shape[0] != n:
        raise ValueError(f"標籤數 {n} 與初始張量的批次 {x.shape[0]} 不符")

    def predict(state: Tensor, timestep: object) -> Tensor:
        t = torch.full((n,), int(timestep), device=device, dtype=torch.int64)
        return guided_prediction(model, state, t, labels, w)

    return midpoint_integrate(predict, x, midpoint_plan(schedule, steps, grid), MIDPOINT_GRIDS[grid], on_step)


__all__ = [
    "CLEAN",
    "MIDPOINT_GRIDS",
    "MIDPOINT_VARIABLES",
    "NoiseLevel",
    "ddim_coefficients",
    "ddim_midpoint_sample",
    "ddim_move",
    "ddim_sample",
    "ddim_timesteps",
    "flow_grid_timesteps",
    "midpoint_integrate",
    "midpoint_plan",
    "midpoint_update",
    "noise_levels",
    "second_order_weights",
]
