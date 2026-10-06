# Phase 18 的 A：基準（ε）權重上的三個取樣器（plan.md §4.6、§4.7 第 10 項 (a)、§6）。
"""這一組測試守四件事。

一、**等價**。DDIM 是 (x/√ᾱ, s) 裡的 Euler，Flow Matching 的 Euler 換算後是同一個更新式；中點法的核心在均勻的
Flow Matching 時間上必須與 `flow.midpoint_sample` 給出同一個結果。這些恆等式是「`ddimflow` 與 `euler` 只差網路」
這句話的依據，寫錯的話兩邊的格位比的就不是同一件事。

二、**路徑的終點**。Phase 17 的 Heun 在平滑的解析場上每一條測試都過，缺陷要到「實際的場在終點長什麼樣」才看得出來
（CHANGELOG 2026-10-06-02）。這裡把那個場寫成已知答案：理想的 ε 沿著路徑恰好是殘留雜訊，而網路在最低的幾個雜訊水準
只認得出一部分。節點放在 t = 0 的寫法因此留下雜訊，大小有封閉式；`ddimmid` 與 `midflow` 的節點在積分變數的中點，不留。

三、**階數與呼叫次數**。一般二階公式的權重讓節點取整數時間步之後仍是二階；N 步是 2N 次呼叫、全部在整數時間步上，
`Cell.nfe` 說的也是這個數。

四、**矩陣只往後擴充**：前 246 格不動，33 格接在後面，其他目錄的矩陣一格不多。
"""

from __future__ import annotations

import math

import pytest
import torch

from genlab import registry
from genlab.config import ScheduleConfig, cifar10_profile, get_profile
from genlab.diffusion.ddim import (
    CLEAN,
    NoiseLevel,
    ddim_coefficients,
    ddim_midpoint_sample,
    ddim_move,
    ddim_sample,
    ddim_timesteps,
    flow_grid_timesteps,
    midpoint_integrate,
    midpoint_plan,
    noise_levels,
    second_order_weights,
)
from genlab.diffusion.flow import TIME_SCALE, midpoint_sample
from genlab.diffusion.schedule import NoiseSchedule
from genlab.matrix import (
    AXIS_BY_MODEL_SAMPLER,
    DIFFUSION_SAMPLERS,
    KNOB_BY_SAMPLER,
    MODEL_CALLS_PER_STEP,
    TRAIN_SEEDS,
    Cell,
    build_cifar10_primary_matrix,
    build_cifar10_study_matrix,
    build_main_matrix,
    build_pilot_matrix,
    parse_cell_id,
)
from test_phase16_grids import primary_dir  # noqa: F401  (fixture)

PHASE17_END = 246
PHASE18_SAMPLERS = ("ddimmid", "ddimflow", "midflow")
# 步數在外圈、種子在內圈；每個取樣器先是 w_main 的各個步數，再是 NFE 最少的那一點在 w = 1 的對照
INTEGRATOR_IDS = (
    [f"ddpm_unet_pixel-ddimmid{steps}-w2.0-s{seed}" for steps in (5, 10, 25, 50) for seed in TRAIN_SEEDS]
    + [f"ddpm_unet_pixel-ddimmid5-w1.0-s{seed}" for seed in TRAIN_SEEDS]
    + [f"ddpm_unet_pixel-ddimflow{steps}-w2.0-s{seed}" for steps in (10, 20) for seed in TRAIN_SEEDS]
    + [f"ddpm_unet_pixel-ddimflow10-w1.0-s{seed}" for seed in TRAIN_SEEDS]
    + [f"ddpm_unet_pixel-midflow{steps}-w2.0-s{seed}" for steps in (5, 10) for seed in TRAIN_SEEDS]
    + [f"ddpm_unet_pixel-midflow5-w1.0-s{seed}" for seed in TRAIN_SEEDS]
)
PHASE18_INTEGRATOR_END = PHASE17_END + len(INTEGRATOR_IDS)

SHAPE = (3, 1, 4, 4)


def _schedule(timesteps: int = 1000) -> NoiseSchedule:
    return NoiseSchedule() if timesteps == 1000 else NoiseSchedule(ScheduleConfig.for_timesteps(timesteps))


class _PathModel:
    """沿著路徑的理想 ε 模型：狀態是 α_t·D + σ_t·e 時回傳 e。

    `gain(t)` 小於 1 的時間步模擬「網路認不出那個水準的雜訊」——回傳的是殘留雜訊的一部分。記下每次呼叫的時間步。
    """

    null_label_index = 10

    def __init__(self, schedule: NoiseSchedule, image: torch.Tensor, gain=None) -> None:  # noqa: ANN001
        self.levels = noise_levels(schedule)
        self.image = image
        self.gain = gain if gain is not None else (lambda t: 1.0)
        self.calls: list[torch.Tensor] = []

    def __call__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.calls.append(t.clone())
        step = int(t[0])
        assert bool((t == step).all())
        level = self.levels[step]
        # 有引導時條件與無條件串成一批：影像每一列都相同，取一列來廣播
        return self.gain(step) * (x - level.alpha * self.image[:1]) / level.sigma


class _SmoothModel:
    """有界、對 x 平滑的 ε 場，用來量收斂階數；與時間步無關，所以 (u, s) 裡的方程只透過 α(s) 依賴 s。"""

    null_label_index = 10

    def __call__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x) + 0.3 * torch.sin(2.0 * x)


def _velocity(flow: torch.Tensor, tau: float) -> torch.Tensor:
    return 0.8 * torch.sin(flow) - 0.5 * tau * flow + 0.4


class _FlowFieldModel:
    """由一個平滑的速度場換算出來的 ε 模型：ε̂ = x_F − τ·v(x_F, τ)，x_F = x/(α + σ)。

    收斂階數要在「兩個積分變數裡都平滑」的場上量。隨手寫一個有界的 ε 場不行：它在高雜訊端不接近 x，換算成速度
    (x_F − ε̂)/τ 之後在 τ → 0 發散，flow 時間裡的方法就看不出階數。
    """

    null_label_index = 10

    def __init__(self, schedule: NoiseSchedule) -> None:
        self.levels = noise_levels(schedule)

    def __call__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        level = self.levels[int(t[0])]
        flow = x / (level.alpha + level.sigma)
        return flow - level.flow_time * _velocity(flow, level.flow_time)


def _flow_field_solution(schedule: NoiseSchedule, x_init: torch.Tensor, steps: int = 4000) -> torch.Tensor:
    """同一個場的高精度解：在 flow 時間裡對速度場做四階 Runge–Kutta，與被測的程式沒有共用任何一行。"""
    start = noise_levels(schedule)[schedule.num_timesteps - 1]
    tau, width = start.flow_time, (1.0 - start.flow_time) / steps
    x = x_init / (start.alpha + start.sigma)
    for _ in range(steps):
        k1 = _velocity(x, tau)
        k2 = _velocity(x + 0.5 * width * k1, tau + 0.5 * width)
        k3 = _velocity(x + 0.5 * width * k2, tau + 0.5 * width)
        k4 = _velocity(x + width * k3, tau + width)
        x, tau = x + width / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4), tau + width
    return x


def _x_init(seed: int = 3) -> torch.Tensor:
    return torch.randn(SHAPE, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def _labels() -> torch.Tensor:
    return torch.arange(SHAPE[0]) % 10


def _generator(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# --------------------------------------------------------------------------------------
# 雜訊水準、一步 DDIM、權重
# --------------------------------------------------------------------------------------


def test_noise_levels_follow_the_schedule() -> None:
    schedule = _schedule()
    levels = noise_levels(schedule)
    assert len(levels) == 1000
    for step in (0, 1, 500, 999):
        abar = float(schedule.alphas_cumprod[step].double())
        assert levels[step].alpha == pytest.approx(math.sqrt(abar), rel=1e-12)
        assert levels[step].sigma == pytest.approx(math.sqrt(1.0 - abar), rel=1e-12)
        assert levels[step].ratio == pytest.approx(levels[step].sigma / levels[step].alpha)
    # flow 時間隨雜訊減少而增加：最吵的時間步接近 0（但不是 0），t = 0 接近 1
    times = [level.flow_time for level in levels]
    assert all(later < earlier for earlier, later in zip(times, times[1:]))
    assert 0.0 < times[999] < 0.01 and 0.98 < times[0] < 1.0
    assert CLEAN.ratio == 0.0 and CLEAN.flow_time == 1.0
    # Flow Matching 的時間 τ 就是 (τ, 1 − τ) 這個水準的 flow 時間
    assert NoiseLevel(0.3, 0.7).flow_time == pytest.approx(0.3)


def test_ddim_move_is_the_ddim_update() -> None:
    """`ddim_move` 與 `ddim_coefficients`（η = 0）是同一個更新式；最後一步走到 `CLEAN` 就是 x̂_0。"""
    schedule = _schedule()
    levels = noise_levels(schedule)
    x, eps = _x_init(1), _x_init(2)
    for start, end in ((999, 777), (500, 499), (111, 0)):
        t = torch.full((SHAPE[0],), start, dtype=torch.int64)
        x0_hat = schedule.predict_x0_from_eps(x.float(), t, eps.float()).double()
        prev_sqrt, direction, _ = ddim_coefficients(schedule.alphas_cumprod[start], schedule.alphas_cumprod[end], 0.0)
        expected = prev_sqrt * x0_hat + direction * eps
        assert torch.allclose(ddim_move(x, eps, levels[start], levels[end]), expected, rtol=1e-4, atol=1e-4)
    level = levels[111]
    assert torch.allclose(ddim_move(x, eps, level, CLEAN), (x - level.sigma * eps) / level.alpha, rtol=1e-12, atol=1e-12)


def test_ddim_move_is_an_euler_step_in_flow_time() -> None:
    """同樣兩個訊雜比之間，Flow Matching 的 Euler（速度由 ε̂ 換算）與 DDIM 是同一個更新。"""
    levels = noise_levels(_schedule())
    x, eps = _x_init(4), _x_init(5)
    for start, end in ((999, 649), (335, 256), (72, 30)):
        a, b = levels[start], levels[end]
        flow_state = x / (a.alpha + a.sigma)
        velocity = (flow_state - eps) / a.flow_time
        euler = (flow_state + (b.flow_time - a.flow_time) * velocity) * (b.alpha + b.sigma)
        assert torch.allclose(ddim_move(x, eps, a, b), euler, rtol=1e-10, atol=1e-10)


def test_second_order_weights() -> None:
    assert second_order_weights(0.5) == (0.0, 1.0)
    first, second = second_order_weights(0.4)
    assert first + second == pytest.approx(1.0) and second * 0.4 == pytest.approx(0.5)
    for bad in (0.0, 1.0, -0.2, 1.3):
        with pytest.raises(ValueError):
            second_order_weights(bad)


# --------------------------------------------------------------------------------------
# 格點與節點
# --------------------------------------------------------------------------------------


def test_the_flow_grid_maps_uniform_flow_times_to_timesteps() -> None:
    schedule = _schedule()
    times = [level.flow_time for level in noise_levels(schedule)]
    for steps in (5, 10, 20, 50, 100):
        sequence = flow_grid_timesteps(schedule, steps)
        assert len(sequence) == steps and sequence[0] == 999
        assert all(later < earlier for earlier, later in zip(sequence, sequence[1:]))
        spacing = (1.0 - times[999]) / steps
        for k, step in enumerate(sequence):
            # 最近的整數時間步離目標不到一個時間步的 flow 時間間隔，遠小於格點的間隔
            assert abs(times[step] - (times[999] + spacing * k)) < 0.004
    # 5 步的格點是 10 步的偶數項：Flow Matching 的中點法走 Euler-2N 的同一批時間，這裡也一樣
    assert flow_grid_timesteps(schedule, 5) == flow_grid_timesteps(schedule, 10)[0::2]
    assert flow_grid_timesteps(schedule, 10) == [999, 649, 521, 422, 335, 256, 185, 124, 72, 30]
    with pytest.raises(ValueError):
        flow_grid_timesteps(schedule, 0)
    with pytest.raises(ValueError, match="太多"):
        flow_grid_timesteps(_schedule(50), 60)


@pytest.mark.parametrize("steps", [5, 10, 25, 50])
def test_ddimmid_pairs_the_moves_of_ddim_2n_and_keeps_its_node_mid_step(steps: int) -> None:
    schedule = _schedule()
    levels = noise_levels(schedule)
    plan = midpoint_plan(schedule, steps, "ddim")
    assert [row[0] for row in plan] == ddim_timesteps(1000, 2 * steps)[0::2]
    assert plan[-1][4] is CLEAN
    for index, (start, start_level, node, node_level, end_level) in enumerate(plan):
        end = plan[index + 1][0] if index + 1 < len(plan) else -1
        assert end < node < start and start_level == levels[start] and node_level == levels[node]
        c = (start_level.ratio - node_level.ratio) / (start_level.ratio - end_level.ratio)
        assert 0.3 < c < 0.7
    # 最後一步的節點帶著那一步起點一半左右的雜訊，不在低雜訊端
    last = plan[-1]
    assert 0.3 < last[3].ratio / last[1].ratio < 0.7


def test_the_nodes_for_five_steps_are_those_of_the_prototype() -> None:
    schedule = _schedule()
    assert [(row[0], row[2]) for row in midpoint_plan(schedule, 5, "ddim")] == [
        (999, 941), (777, 712), (555, 480), (333, 243), (111, 54)]
    assert [(row[0], row[2]) for row in midpoint_plan(schedule, 5, "flow")] == [
        (999, 649), (521, 422), (335, 256), (185, 124), (72, 30)]
    # flow 格點的節點落在 `ddimflow` 2N 步的奇數項上，至多差一個時間步（兩者各自取最近的整數）：
    # 兩個取樣器呼叫網路的訊雜比是同一批，與 Flow Matching 的中點法對 Euler-2N 的關係相同
    for steps in (5, 10, 20):
        plan = midpoint_plan(schedule, steps, "flow")
        visited = sorted([row[0] for row in plan] + [row[2] for row in plan], reverse=True)
        assert all(abs(a - b) <= 1 for a, b in zip(visited, flow_grid_timesteps(schedule, 2 * steps)))
        assert visited[0::2] == flow_grid_timesteps(schedule, steps)


def test_the_plan_refuses_too_many_steps_and_unknown_grids() -> None:
    small = _schedule(50)
    assert len(midpoint_plan(small, 10, "ddim")) == 10
    # 2N = 48 還放得下：每一步裡恰好夾著一個時間步
    assert all(row[2] in range(0, row[0]) for row in midpoint_plan(small, 24, "ddim"))
    with pytest.raises(ValueError, match="2N < T"):
        midpoint_plan(small, 25, "ddim")
    with pytest.raises(ValueError):
        midpoint_plan(small, 40, "flow")
    with pytest.raises(ValueError, match="格點"):
        midpoint_plan(small, 5, "uniform")
    with pytest.raises(ValueError):
        midpoint_plan(small, 0, "ddim")


# --------------------------------------------------------------------------------------
# 恆等式
# --------------------------------------------------------------------------------------


def test_ddim_sample_without_timesteps_is_unchanged_and_accepts_its_own_sequence() -> None:
    """不給 `timesteps` 時逐位元不變；把它自己的子序列傳回去也逐位元相同。"""
    schedule = _schedule(50)
    model = _SmoothModel()
    x_init = _x_init().float()
    kwargs = dict(steps=10, w=2.0, device="cpu", x_init=x_init)
    plain = ddim_sample(model, schedule, SHAPE, _labels(), generator=_generator(), **kwargs)
    explicit = ddim_sample(model, schedule, SHAPE, _labels(), generator=_generator(),
                           timesteps=ddim_timesteps(50, 10), **kwargs)
    assert torch.equal(plain, explicit)
    for bad in ([49, 30, 30, 10], [10, 30, 49], [49, 60], []):
        with pytest.raises(ValueError):
            ddim_sample(model, schedule, SHAPE, _labels(), generator=_generator(), timesteps=bad,
                        steps=len(bad), w=1.0, device="cpu", x_init=x_init)
    with pytest.raises(ValueError, match="步數"):
        ddim_sample(model, schedule, SHAPE, _labels(), generator=_generator(), timesteps=[49, 20, 0],
                    steps=10, w=1.0, device="cpu", x_init=x_init)


def test_ddimflow_is_euler_on_the_flow_grid() -> None:
    """`ddim_sample` 走 flow 格點，逐步等於「在 flow 時間裡用換算出來的速度做 Euler」。"""
    schedule = _schedule()
    levels = noise_levels(schedule)
    model = _SmoothModel()
    sequence = flow_grid_timesteps(schedule, 10)
    x_init = _x_init()
    ours = ddim_sample(model, schedule, SHAPE, _labels(), steps=10, w=1.0, generator=_generator(), device="cpu",
                       x_init=x_init, timesteps=sequence)
    state = x_init.clone()
    for index, step in enumerate(sequence):
        a = levels[step]
        b = levels[sequence[index + 1]] if index + 1 < len(sequence) else CLEAN
        eps = model(state, torch.full((SHAPE[0],), step), _labels())
        flow_state = state / (a.alpha + a.sigma)
        flow_state = flow_state + (b.flow_time - a.flow_time) * (flow_state - eps) / a.flow_time
        state = flow_state * (b.alpha + b.sigma)
    assert torch.allclose(ours, state, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("steps", [1, 4, 9])
def test_the_core_on_uniform_flow_times_is_the_flow_matching_midpoint(steps: int) -> None:
    """核心以 flow 時間為變數、節點恰在中點時，就是 `flow.midpoint_sample`。

    Flow Matching 的取樣器從 τ = 0 出發，而 ε 換算成速度要除以 τ；所以比的是同一個速度場在 [τ₀, 1] 上的積分：
    核心直接走那一段，`midpoint_sample` 走把時間線性壓到 [0, 1] 的同一個場。
    """
    tau0 = 0.05

    def velocity(x: torch.Tensor, tau: float) -> torch.Tensor:
        return torch.sin(x) + 0.3 * tau * x

    class _Rescaled:
        null_label_index = 10

        def __call__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            tau = tau0 + (1.0 - tau0) * float(t[0]) / TIME_SCALE
            return (1.0 - tau0) * velocity(x, tau)

    x_init = _x_init()
    reference = midpoint_sample(_Rescaled(), SHAPE, _labels(), steps=steps, w=1.0, generator=_generator(),
                                device="cpu", x_init=x_init)
    width = (1.0 - tau0) / steps
    plan = []
    for k in range(steps):
        start, node = tau0 + k * width, tau0 + (k + 0.5) * width
        end = CLEAN if k + 1 == steps else NoiseLevel(start + width, 1.0 - start - width)
        plan.append((start, NoiseLevel(start, 1.0 - start), node, NoiseLevel(node, 1.0 - node), end))
    # (τ, 1 − τ) 這種水準下狀態就是 Flow Matching 的狀態，ε̂ = x − τ·v
    ours = midpoint_integrate(lambda x, tau: x - tau * velocity(x, tau), x_init, plan, "flow")
    assert torch.allclose(ours, reference, rtol=1e-10, atol=1e-10)


# --------------------------------------------------------------------------------------
# 路徑的終點
# --------------------------------------------------------------------------------------


def _image() -> torch.Tensor:
    return torch.linspace(-0.8, 0.9, SHAPE[1] * SHAPE[2] * SHAPE[3], dtype=torch.float64).reshape(SHAPE[1:]).expand(SHAPE).clone()


@pytest.mark.parametrize("steps", [3, 5, 10])
def test_all_three_land_on_the_denoised_image_when_the_residual_noise_decays_linearly(steps: int) -> None:
    """理想的 ε 沿著路徑是常數（殘留雜訊線性衰減）：一階與兩個二階取樣器都恰好落在去噪後的影像上。"""
    schedule = _schedule()
    image = _image()
    kwargs = dict(w=1.0, generator=_generator(), device="cpu", x_init=_x_init())
    model = _PathModel(schedule, image)
    # `ddim_sample` 的係數來自排程的 float32 表，所以它只準到 1e-6 左右；中點法的係數是 float64
    for result, tolerance in (
        (ddim_sample(model, schedule, SHAPE, _labels(), steps=2 * steps, **kwargs), 1e-5),
        (ddim_sample(model, schedule, SHAPE, _labels(), steps=2 * steps, timesteps=flow_grid_timesteps(schedule, 2 * steps), **kwargs), 1e-5),
        (ddim_midpoint_sample(model, schedule, SHAPE, _labels(), steps=steps, grid="ddim", **kwargs), 1e-9),
        (ddim_midpoint_sample(model, schedule, SHAPE, _labels(), steps=steps, grid="flow", **kwargs), 1e-9),
    ):
        assert torch.allclose(result, image, rtol=0, atol=tolerance)


def test_a_node_at_the_low_noise_end_leaves_noise_and_the_midpoint_does_not() -> None:
    """Heun 那一類缺陷的已知答案（Phase 17 漏掉的檢查）。

    網路在最低的幾個雜訊水準只認得出一部分雜訊（`gain` < 1）。把第二次取值放在 DDIM-2N 的奇數格點，最後一步的節點是
    t = 0：那一步的更新是 u = u_a − s_a·(b₁·e + b₂·g·e)，留下 s_a·b₂·(1 − g)·e。`ddimmid` 與 `midflow` 的節點在
    積分變數的中點、遠在那幾個水準之上，所以恰好落在去噪後的影像上。
    """
    schedule = _schedule()
    levels = noise_levels(schedule)
    image, x_init = _image(), _x_init()
    recognised = 0.3

    def gain(step: int) -> float:
        return recognised if step <= 2 else 1.0

    def predict_with(model: _PathModel):  # noqa: ANN202
        return lambda x, step: model(x, torch.full((SHAPE[0],), int(step)), _labels())

    steps = 5
    sequence = ddim_timesteps(1000, 2 * steps)
    starts, odd = sequence[0::2], sequence[1::2]
    assert odd[-1] == 0
    plan = [(a, levels[a], m, levels[m], levels[starts[i + 1]] if i + 1 < steps else CLEAN)
            for i, (a, m) in enumerate(zip(starts, odd))]
    defective = midpoint_integrate(predict_with(_PathModel(schedule, image, gain)), x_init, plan, "ratio")
    noise = (x_init - levels[999].alpha * image) / levels[999].sigma
    last = levels[starts[-1]]
    late = second_order_weights((last.ratio - levels[0].ratio) / last.ratio)[1]
    leftover = last.ratio * late * (1.0 - recognised)
    assert leftover > 0.1  # 與影像本身同量級的十分之一：肉眼看得到的雜訊
    assert torch.allclose(defective - image, leftover * noise, rtol=1e-6, atol=1e-9)

    kwargs = dict(w=1.0, generator=_generator(), device="cpu", x_init=x_init)
    for grid in ("ddim", "flow"):
        clean = ddim_midpoint_sample(_PathModel(schedule, image, gain), schedule, SHAPE, _labels(), steps=steps, grid=grid, **kwargs)
        assert torch.allclose(clean, image, rtol=0, atol=1e-9), grid


# --------------------------------------------------------------------------------------
# 階數、呼叫次數、初始雜訊
# --------------------------------------------------------------------------------------


def _error(sampler, steps: int, reference: torch.Tensor) -> float:  # noqa: ANN001
    return float((sampler(steps) - reference).abs().max())


def _order(sampler, reference: torch.Tensor, coarse: int, fine: int) -> float:  # noqa: ANN001
    """由兩個步數的誤差估計收斂階數。"""
    return math.log(_error(sampler, coarse, reference) / _error(sampler, fine, reference)) / math.log(fine / coarse)


def test_both_midpoint_samplers_are_second_order_and_ddim_is_first() -> None:
    """平滑場上，中點法的誤差隨步數的平方下降，DDIM 隨步數的一次方；參考解是獨立的四階解。

    `ddimmid` 的格點與節點都取整數時間步，相鄰兩個步數之間的比值因此在 4 上下跳動，階數要跨幾次加倍來看。
    """
    schedule = _schedule()
    model = _FlowFieldModel(schedule)
    x_init = _x_init()
    kwargs = dict(w=1.0, generator=_generator(), device="cpu", x_init=x_init)
    reference = _flow_field_solution(schedule, x_init)

    def ddimmid(steps: int) -> torch.Tensor:
        return ddim_midpoint_sample(model, schedule, SHAPE, _labels(), steps=steps, grid="ddim", **kwargs)

    def midflow(steps: int) -> torch.Tensor:
        return ddim_midpoint_sample(model, schedule, SHAPE, _labels(), steps=steps, grid="flow", **kwargs)

    def ddim(steps: int) -> torch.Tensor:
        return ddim_sample(model, schedule, SHAPE, _labels(), steps=2 * steps, **kwargs)

    def ddimflow(steps: int) -> torch.Tensor:
        return ddim_sample(model, schedule, SHAPE, _labels(), steps=2 * steps,
                           timesteps=flow_grid_timesteps(schedule, 2 * steps), **kwargs)

    assert 1.7 < _order(ddimmid, reference, 5, 80) < 2.3
    assert 1.9 < _order(midflow, reference, 10, 40) < 2.2
    assert 0.9 < _order(ddim, reference, 10, 80) < 1.2
    assert 0.9 < _order(ddimflow, reference, 10, 40) < 1.2
    # 相同的呼叫次數下，二階的誤差遠小於同格點的一階
    assert _error(ddimmid, 10, reference) < 0.1 * _error(ddim, 10, reference)
    assert _error(midflow, 10, reference) < 0.1 * _error(ddimflow, 10, reference)


def test_midpoint_weights_off_centre_would_be_first_order() -> None:
    """節點不在正中間時仍用 (0, 1) 的權重，方法就退化成一階——這是為什麼權重要跟著 c 走。"""
    schedule = _schedule()
    levels = noise_levels(schedule)
    model = _FlowFieldModel(schedule)
    x_init = _x_init()
    reference = _flow_field_solution(schedule, x_init)

    def predict(x: torch.Tensor, step: int) -> torch.Tensor:
        return model(x, torch.full((SHAPE[0],), step), _labels())

    def off_centre(steps: int, generic: bool) -> float:
        # 節點取每一步裡 s 落在四分之一處的時間步；`generic` 用一般權重，否則硬用中點法的 (0, 1)
        starts = ddim_timesteps(1000, 2 * steps)[0::2]
        x = x_init.clone()
        for index, start in enumerate(starts):
            last = index + 1 == len(starts)
            end_level = CLEAN if last else levels[starts[index + 1]]
            target = levels[start].ratio + 0.25 * (end_level.ratio - levels[start].ratio)
            node = min(range(0 if last else starts[index + 1] + 1, start), key=lambda t: abs(levels[t].ratio - target))
            eps_start = predict(x, start)
            eps_node = predict(ddim_move(x, eps_start, levels[start], levels[node]), node)
            c = (levels[start].ratio - levels[node].ratio) / (levels[start].ratio - end_level.ratio)
            first, second = second_order_weights(c) if generic else (0.0, 1.0)
            slope = first * eps_start + second * eps_node
            x = (end_level.alpha / levels[start].alpha) * x + end_level.alpha * (end_level.ratio - levels[start].ratio) * slope
        return float((x - reference).abs().max())

    assert off_centre(10, True) / off_centre(40, True) > 10.0   # 二階：兩次加倍降到十六分之一左右
    assert off_centre(10, False) / off_centre(40, False) < 5.0  # 一階：降到四分之一左右


@pytest.mark.parametrize("w", [1.0, 2.0])
@pytest.mark.parametrize(("sampler", "steps"), [("ddimmid", 5), ("midflow", 5), ("ddimflow", 10)])
def test_the_calls_match_the_cell_and_all_fall_on_integer_timesteps(sampler: str, steps: int, w: float) -> None:
    schedule = _schedule()
    model = _PathModel(schedule, _image())
    cell = Cell("ddpm_unet_pixel", sampler, steps, w, 0)
    registry.diffusion_sampler(cell, model, schedule)(
        shape=SHAPE, labels=_labels(), w=w, generator=_generator(), device="cpu")
    # 有引導時條件與無條件串成一批、一次前向，所以每次呼叫是 2n 列；NFE 以列數計
    rows = sum(int(t.shape[0]) for t in model.calls)
    assert rows == cell.nfe * SHAPE[0]
    assert len(model.calls) == steps * MODEL_CALLS_PER_STEP.get(sampler, 1) == 10
    for t in model.calls:
        assert t.dtype == torch.int64 and 0 <= int(t.min()) and int(t.max()) <= 999
    visited = [int(t[0]) for t in model.calls]
    if sampler == "ddimflow":
        assert visited == flow_grid_timesteps(schedule, steps)
    else:
        plan = midpoint_plan(schedule, steps, "ddim" if sampler == "ddimmid" else "flow")
        assert visited == [step for row in plan for step in (row[0], row[2])]
    # 相同 NFE 下與既有的 DDIM 格位等量
    assert cell.nfe == Cell("ddpm_unet_pixel", "ddim", 10, w, 0).nfe


def test_the_midpoint_samplers_start_from_the_same_noise_as_ddim_and_report_their_steps() -> None:
    schedule = _schedule(50)
    seen: dict[str, torch.Tensor] = {}

    class _Recorder(_SmoothModel):
        def __init__(self, name: str) -> None:
            self.name = name

        def __call__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            seen.setdefault(self.name, x.clone())
            return super().__call__(x, t, y)

    ddim_sample(_Recorder("ddim"), schedule, SHAPE, _labels(), steps=10, w=1.0, generator=_generator(5), device="cpu")
    steps_seen: list[int] = []
    for grid in ("ddim", "flow"):
        out = ddim_midpoint_sample(_Recorder(grid), schedule, SHAPE, _labels(), steps=5, w=1.0, generator=_generator(5),
                                   device="cpu", grid=grid, on_step=lambda step, x: steps_seen.append(step))
        assert out.dtype == torch.float32 and torch.equal(seen[grid], seen["ddim"])
    assert steps_seen == [row[0] for grid in ("ddim", "flow") for row in midpoint_plan(schedule, 5, grid)]
    with pytest.raises(ValueError):
        ddim_midpoint_sample(_SmoothModel(), schedule, SHAPE, torch.arange(2), steps=5, w=1.0, generator=_generator(),
                             device="cpu", x_init=_x_init())


def test_the_midpoint_samplers_do_not_clamp() -> None:
    class _Big(_SmoothModel):
        def __call__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.full_like(x, -50.0)

    for grid in ("ddim", "flow"):
        out = ddim_midpoint_sample(_Big(), _schedule(50), SHAPE, _labels(), steps=5, w=1.0, generator=_generator(),
                                   device="cpu", grid=grid)
        assert float(out.abs().max()) > 1.0


# --------------------------------------------------------------------------------------
# 名字、登錄表、矩陣
# --------------------------------------------------------------------------------------


def test_the_three_samplers_are_registered_on_the_baseline_only() -> None:
    assert DIFFUSION_SAMPLERS[-3:] == PHASE18_SAMPLERS
    assert MODEL_CALLS_PER_STEP == {"heun": 2, "midpoint": 2, "ddimmid": 2, "midflow": 2}
    for sampler in PHASE18_SAMPLERS:
        assert KNOB_BY_SAMPLER[sampler] == "w" and sampler.isalpha()
        assert AXIS_BY_MODEL_SAMPLER[("ddpm_unet_pixel", sampler)] == "A"
        assert [model for (model, name) in AXIS_BY_MODEL_SAMPLER if name == sampler] == ["ddpm_unet_pixel"]
        assert sampler in registry.spec("ddpm_unet_pixel").samplers
        for other in ("fm_unet_pixel", "ddpm_unet_latent", "ddpm_dit_pixel", "ddpm_dit_latent"):
            assert sampler not in registry.spec(other).samplers
    # cell id 的文法切得開：取樣器名只有字母，步數緊接在後
    for cell_id in ("ddpm_unet_pixel-ddimmid5-w2.0-s0", "ddpm_unet_pixel-ddimflow10-w1.0-s2", "ddpm_unet_pixel-midflow10-w2.0-s1"):
        assert parse_cell_id(cell_id).cell_id == cell_id
    assert parse_cell_id("ddpm_unet_pixel-ddimflow10-w1.0-s2").steps == 10
    assert parse_cell_id("ddpm_unet_pixel-ddim50-w2.0-s0").sampler == "ddim"


def test_phase18_appends_the_sampler_cells(primary_dir) -> None:  # noqa: F811
    cells = build_cifar10_primary_matrix(get_profile(False).evaluation)
    assert [c.cell_id for c in cells[PHASE17_END:PHASE18_INTEGRATOR_END]] == INTEGRATOR_IDS
    assert len(INTEGRATOR_IDS) == 33 and len({c.cell_id for c in cells}) == len(cells)
    by_id = {c.cell_id: c for c in cells}
    assert {by_id[i].axis for i in INTEGRATOR_IDS} == {"A"}
    # 每一格的 NFE 都等於一個既有的 DDIM 格位；同格點的對照只在最少的兩個 NFE 點
    for steps in (5, 10, 25, 50):
        assert by_id[f"ddpm_unet_pixel-ddimmid{steps}-w2.0-s0"].nfe == by_id[f"ddpm_unet_pixel-ddim{2 * steps}-w2.0-s0"].nfe
    for steps in (5, 10):
        nfe = by_id[f"ddpm_unet_pixel-midflow{steps}-w2.0-s0"].nfe
        assert nfe == by_id[f"ddpm_unet_pixel-ddimflow{2 * steps}-w2.0-s0"].nfe
        assert nfe == by_id[f"fm_unet_pixel-midpoint{steps}-w2.0-s0"].nfe == by_id[f"fm_unet_pixel-euler{2 * steps}-w2.0-s0"].nfe
    assert {by_id[i].nfe for i in INTEGRATOR_IDS if "-w1.0-" in i} == {10}
    # 基準的三個種子與既有的 DDIM 格位共用初始雜訊：階數與離散化的對比是逐種子配對的
    assert by_id["ddpm_unet_pixel-ddimmid5-w2.0-s1"].gen_seed == by_id["ddpm_unet_pixel-ddim10-w2.0-s1"].gen_seed


def test_no_other_matrix_gains_a_phase18_sampler() -> None:
    for cells, count in (
        (build_main_matrix(), 153),
        (build_pilot_matrix(cifar10_profile().evaluation), 22),
        (build_cifar10_study_matrix(cifar10_profile(2, 12).evaluation), 150),
    ):
        assert len(cells) == count
        assert not any(c.sampler in PHASE18_SAMPLERS for c in cells)


def test_the_registry_refuses_the_samplers_on_other_models() -> None:
    profile = get_profile(True)
    loaded = registry.LoadedModel(registry.spec("fm_unet_pixel"), profile, _SmoothModel(), None)
    for sampler in PHASE18_SAMPLERS:
        # spec 沒列的取樣器在組取樣器之前就被擋下：速度模型交給 ε 的取樣器，圖照樣畫得出來，只是全錯
        with pytest.raises(ValueError, match="沒有取樣器"):
            registry.build_sampler(Cell("ddpm_unet_pixel", sampler, 5, 1.0, 0), loaded, _schedule(50), device="cpu")


# --------------------------------------------------------------------------------------
# 表與 F15（plan.md §4.7 第 10 項 (a)、§4.10 的 Phase 18 段）
# --------------------------------------------------------------------------------------

# 合成的 TSTR（w = 2，依 NFE）：每個設定一條曲線，另加逐種子 +0.4 pp 的共同項（配對差因此不含它）。
_FACTOR_TSTR = {
    "ddim": {20: 0.620, 40: 0.660, 100: 0.680, 200: 0.690},
    "ddimmid": {20: 0.650, 40: 0.670, 100: 0.685, 200: 0.690},
    "ddimflow": {20: 0.610, 40: 0.655},
    "midflow": {20: 0.665, 40: 0.675},
    "euler": {20: 0.607, 40: 0.656, 100: 0.680, 200: 0.683},
    "midpoint": {20: 0.670, 40: 0.676, 100: 0.685, 200: 0.689},
}
_JITTER = (-0.0005, 0.0, 0.0005)


def _write_factor_cells(directory, *, ddimmid_at_200: float = 0.690) -> None:
    """整個矩陣的合成格位。`ddimmid` 在 NFE 20 與 40、`midflow` 在 NFE 20 各有 ±0.05 pp 的逐種子抖動，配對差才有標準差。"""
    from test_phase15_families import _write_cell

    curves = {**_FACTOR_TSTR, "ddimmid": {**_FACTOR_TSTR["ddimmid"], 200: ddimmid_at_200}}
    for cell in build_cifar10_primary_matrix(get_profile(False).evaluation):
        tstr = 0.60 + 0.006 * cell.train_seed
        label = cell.sampler if (cell.model, cell.sampler) in {
            ("ddpm_unet_pixel", "ddim"), ("ddpm_unet_pixel", "ddimmid"), ("ddpm_unet_pixel", "ddimflow"),
            ("ddpm_unet_pixel", "midflow"), ("fm_unet_pixel", "euler"), ("fm_unet_pixel", "midpoint")} else None
        if label is not None and cell.w == 2.0 and cell.nfe in curves[label]:
            tstr = curves[label][cell.nfe] + 0.004 * cell.train_seed
            if (label == "ddimmid" and cell.nfe in (20, 40)) or (label == "midflow" and cell.nfe == 20):
                tstr += _JITTER[cell.train_seed]
        _write_cell(directory, cell, tstr=tstr)


def test_the_factor_table_separates_network_order_and_discretisation(primary_dir) -> None:  # noqa: F811
    from conftest import load_script

    aggregate = load_script("aggregate")
    _write_factor_cells(primary_dir)
    cells = aggregate.load_cells()
    summary = aggregate.factor_summary(cells, 2.0)
    assert summary["nfe"] == [20, 40, 100, 200] and summary["primary_nfe"] == 20
    tstr = summary["contrasts"]["TSTR (pp)"]

    # 階數（配對）：四個 NFE 點合併，只有 20 與 40 有 ±0.05 pp 的抖動 → s_d = √(2·2·0.05² / 8)，自由度 8
    order = tstr[("order", "ddimmid", "ddim")]
    assert order["paired"] and order["dof"] == 8 and order["pooled_std"] == pytest.approx(math.sqrt(4 * 0.05**2 / 8))
    assert order["points"][20]["difference"] == pytest.approx(3.0) and len(order["points"][20]["per_seed"]) == 3
    assert order["points"][20]["threshold"] == pytest.approx(2.306 * order["pooled_std"] / math.sqrt(3))
    assert order["points"][20]["own_std"] == pytest.approx(0.05)
    assert order["points"][20]["own_threshold"] == pytest.approx(4.303 * 0.05 / math.sqrt(3))
    assert not order["points"][20]["wide"]
    # flow 格點上的階數只有兩個 NFE 點：自由度 4
    assert tstr[("order", "midflow", "ddimflow")]["dof"] == 4
    assert tstr[("order", "midflow", "ddimflow")]["points"][20]["difference"] == pytest.approx(5.5)
    assert sorted(tstr[("order", "midflow", "ddimflow")]["points"]) == [20, 40]

    # 網路（不配對）：兩組合併的 MRD，逐點各算；兩組的種子標準差是 0.4 與 0.45 pp（後者多了 ±0.05 pp 的抖動）
    network = tstr[("network", "midpoint", "midflow")]
    assert not network["paired"] and network["points"][20]["difference"] == pytest.approx(0.5)
    pooled = math.sqrt((0.4**2 + 0.45**2) / 2)
    assert network["points"][20]["threshold"] == pytest.approx(aggregate.minimum_resolvable_difference(pooled, 3, 4), rel=1e-6)
    assert tstr[("network", "euler", "ddimflow")]["points"][20]["difference"] == pytest.approx(-0.3)

    # 離散化：一階只差格點，二階連積分變數一起換；兩者都是配對的
    assert tstr[("discretisation", "ddimflow", "ddim")]["points"][20]["difference"] == pytest.approx(-1.0)
    assert tstr[("discretisation", "midflow", "ddimmid")]["points"][20]["difference"] == pytest.approx(1.5)

    verdicts = summary["verdicts"]
    assert verdicts[("order", "ddimmid", "ddim")] == "above" and verdicts[("order", "midflow", "ddimflow")] == "above"
    assert verdicts[("network", "midpoint", "midflow")] == "inside" and verdicts[("network", "euler", "ddimflow")] == "inside"
    assert verdicts[("discretisation", "ddimflow", "ddim")] == "below"

    # 兩條路徑的三段之和都等於 Phase 17 的那個差
    assert [p["name"] for p in summary["paths"]] == ["先換階數", "先換格點"]
    for path_info in summary["paths"]:
        assert path_info["total"] == pytest.approx(5.0) and path_info["sum"] == pytest.approx(5.0)
    assert [value for _, value in summary["paths"][0]["segments"]] == pytest.approx([3.0, 1.5, 0.5])
    assert [value for _, value in summary["paths"][1]["segments"]] == pytest.approx([-1.0, 5.5, 0.5])
    assert summary["check"]["nfe"] == 200 and summary["check"]["verdict"] == "inside"

    md_path, csv_path = aggregate.write_integrator_factor_tables(cells)
    text = md_path.read_text(encoding="utf-8")
    main = text[text.index("## w = 2"):text.index("## w = 1")]
    assert "- 階數（ε 網路，DDIM 的格點）：`ddimmid` − `ddim` = +3.00 pp" in main and "**高出門檻**" in main
    assert "- 網路（二階，flow 格點）：`midpoint` − `midflow` = +0.50 pp" in main and "**在門檻內，分不出來**" in main
    assert "`midpoint` − `ddim` = +5.00 pp，先換階數：階數 +3.00，離散化 +1.50，網路 +0.50（和 +5.00）" in main
    assert "`midpoint` − `ddim` = +5.00 pp，先換格點：離散化 -1.00，階數 +5.50，網路 +0.50（和 +5.00）" in main
    assert "收尾的檢查（NFE 200 上 `ddimmid` − `ddim` = +0.00 pp" in main and "在門檻內" in main
    assert "只用它算的門檻是" in main
    assert "## w = 1" in text and "主要的點是 NFE 10" in text
    for caveat in ("訓練目標、路徑與訓練時看到的雜訊分布", "八個角缺兩個", "連積分變數一起換", "實際少用一次呼叫", "沒有對比較的次數做校正"):
        assert caveat in text
    assert "MNIST" not in text
    import csv

    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {r["kind"] for r in rows} == {"configuration", "network", "order", "discretisation"}
    picked = [r for r in rows if (r["w"], r["nfe"], r["metric"], r["kind"], r["label"], r["minus"]) ==
              ("2.0", "20", "TSTR (pp)", "order", "ddimmid", "ddim")]
    assert len(picked) == 1 and float(picked[0]["value"]) == pytest.approx(3.0) and picked[0]["dof"] == "8"

    record = aggregate.make_f15(cells)
    assert record["figure_id"] == "F15" and (primary_dir / "figures" / record["file"]).exists()
    assert "F15" in aggregate.F_SERIES_IDS and aggregate.make_f15 in aggregate.F_SERIES
    assert "MNIST" not in record["caption"]
    # Phase 17 的積分器表不受新格位影響：它只認自己的四個取樣器
    assert aggregate.integrator_summary(cells, 2.0)["nfe"] == [20, 40, 100, 200]
    assert set(aggregate.integrator_summary(cells, 2.0)["samplers"]) == {"Heun", "Midpoint"}


@pytest.mark.parametrize(("value", "reading"), [(0.650, "**低於負的門檻，先查實作再解讀**"), (0.730, "高於門檻，照常解讀")])
def test_the_closing_check_is_asymmetric(primary_dir, value: float, reading: str) -> None:  # noqa: F811
    """`ddimmid50` 明顯低於 `ddim100` 要先查實作；高於它則照常解讀（DDIM 在那個步數還沒有收斂）。"""
    from conftest import load_script

    aggregate = load_script("aggregate")
    _write_factor_cells(primary_dir, ddimmid_at_200=value)
    md_path, _ = aggregate.write_integrator_factor_tables(aggregate.load_cells())
    assert reading in md_path.read_text(encoding="utf-8")


def test_the_factor_verdict_follows_the_rule() -> None:
    from conftest import load_script

    verdict = load_script("aggregate").factor_verdict
    assert verdict(0.5, 1.0) == "inside" and verdict(-1.0, 1.0) == "inside"
    assert verdict(1.2, 1.0) == "above" and verdict(-1.2, 1.0) == "below"
    assert verdict(None, 1.0) == "undetermined" and verdict(0.5, None) == "undetermined"


def test_the_factor_outputs_exist_only_in_the_primary_directory(tmp_path, monkeypatch) -> None:
    from conftest import load_script

    monkeypatch.chdir(tmp_path)
    aggregate = load_script("aggregate")
    assert not aggregate.is_primary_directory()
    fake = [{"model": "ddpm_unet_pixel", "sampler": "ddimmid", "steps": 5, "w": 2.0, "train_seed": 0, "valid": True,
             "efficiency": {"nfe": 20}, "tstr": {"accuracy": 0.6}, "features": {"fd": 5.0, "prdc": {"coverage": 0.9}}}]
    assert aggregate.write_integrator_factor_tables(fake) == ()
    assert aggregate.make_f15(fake) is None
    assert not (tmp_path / "results").exists() and not (tmp_path / "figures").exists()
