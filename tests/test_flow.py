# Flow Matching 的測試（plan.md §4.6、§5 Phase 4 任務 1）。
"""這支測試的核心是一個**閉合解**：常數速度場的 Euler 積分是精確的。

線性路徑 x_t = (1 − t)·x_0 + t·x_1 的真實速度處處等於 x_1 − x_0。一個回傳這個常數的
假模型，用任何步數的 Euler 從 x_0 出發都必須**恰好**走到 x_1——一階方法對常數場沒有
截斷誤差。於是 N = 1 也該準確到浮點精度。這條性質把步長、時間格點、迴圈次數
三件事一起釘死：dt 寫成 1/(N−1)、格點從 1/N 起跳、或多走一步，任何一個都會讓終點偏掉。

沒有這條測試的話，錯誤會以「Flow Matching 的樣本比較糊」的形式出現，而那正是軸向 B
本來就可能得到的結論——一個真正的缺陷會被讀成一個實驗結果。
"""

from __future__ import annotations

import math

import pytest
import torch

from genlab.diffusion.flow import TIME_SCALE, euler_sample, flow_loss, heun_sample, midpoint_sample
from genlab.matrix import Cell


class _ConstantVelocity:
    """回傳固定速度 x1 − x0 的假模型，並記錄它實際被評估過幾列。

    記「列數」而不是「呼叫次數」是刻意的：w ≠ 1 時 `guided_prediction` 把條件與
    無條件沿 batch 維串接成**一次**前向，呼叫次數仍是 steps，但每張影像確實被算了兩次。
    §4.6 的 NFE 定義是「每張影像的網路呼叫次數」，所以要數列。
    """

    null_label_index = 10

    def __init__(self, velocity: torch.Tensor) -> None:
        self.velocity = velocity
        self.rows = 0
        self.times: list[float] = []

    def __call__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.rows += x.shape[0]
        self.times.append(float(t.reshape(-1)[0]))
        return self.velocity.repeat(x.shape[0] // self.velocity.shape[0], 1, 1, 1)


def _endpoints(n: int = 3, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x0 = torch.randn(n, 1, 4, 4, generator=g, dtype=torch.float64)
    x1 = torch.randn(n, 1, 4, 4, generator=g, dtype=torch.float64)
    return x0, x1


# --------------------------------------------------------------------------------------
# Euler：常數速度場的閉合解
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("steps", [1, 10, 50])
def test_euler_recovers_x1_exactly_for_constant_velocity(steps: int) -> None:
    x0, x1 = _endpoints()
    model = _ConstantVelocity(x1 - x0)
    labels = torch.arange(x0.shape[0])

    out = euler_sample(
        model, tuple(x0.shape), labels,
        steps=steps, w=1.0,
        generator=torch.Generator().manual_seed(0), device="cpu", x_init=x0,
    )

    assert out.dtype == torch.float64, "x_init 的 dtype 必須帶到底，否則 float32 撐不住 1e-6"
    assert torch.allclose(out, x1, atol=1e-6), f"N={steps} 沒有走到 x_1"


def test_euler_evaluates_the_velocity_at_the_start_of_each_step() -> None:
    # t = 0, 1/N, …, (N−1)/N（§4.6），乘上 TIME_SCALE 之後才進嵌入。
    x0, x1 = _endpoints()
    model = _ConstantVelocity(x1 - x0)
    steps = 5

    euler_sample(
        model, tuple(x0.shape), torch.arange(x0.shape[0]),
        steps=steps, w=1.0,
        generator=torch.Generator().manual_seed(0), device="cpu", x_init=x0,
    )

    expected = [i / steps * TIME_SCALE for i in range(steps)]
    assert model.times == pytest.approx(expected)
    assert model.times[0] == 0.0, "第一步必須從 t = 0 取速度，不是 1/N"
    assert model.times[-1] < TIME_SCALE, "最後一步的起點是 (N−1)/N，t = 1 不再評估"


@pytest.mark.parametrize(("w", "factor"), [(1.0, 1), (2.0, 2), (0.0, 2), (8.0, 2)])
def test_nfe_per_image_matches_the_protocol_formula(w: float, factor: int) -> None:
    x0, x1 = _endpoints()
    n, steps = x0.shape[0], 7
    model = _ConstantVelocity(x1 - x0)

    euler_sample(
        model, tuple(x0.shape), torch.arange(n),
        steps=steps, w=w,
        generator=torch.Generator().manual_seed(0), device="cpu", x_init=x0,
    )

    assert model.rows / n == steps * factor, "NFE = steps × (2 if w ≠ 1 else 1)（§4.6）"


def test_on_step_reports_completed_steps_and_ends_at_the_return_value() -> None:
    x0, x1 = _endpoints()
    steps = 4
    seen: list[tuple[int, torch.Tensor]] = []

    out = euler_sample(
        _ConstantVelocity(x1 - x0), tuple(x0.shape), torch.arange(x0.shape[0]),
        steps=steps, w=1.0,
        generator=torch.Generator().manual_seed(0), device="cpu", x_init=x0,
        on_step=lambda k, x: seen.append((k, x.clone())),
    )

    assert [k for k, _ in seen] == [1, 2, 3, 4], "k 是已完成的步數，所以 x 在 t = k/N"
    assert torch.equal(seen[-1][1], out)
    # x 在 t = k/N，常數速度下就是 x_0 + (k/N)·(x_1 − x_0)。
    for k, x in seen:
        assert torch.allclose(x, x0 + (k / steps) * (x1 - x0), atol=1e-9)


def test_euler_does_not_clamp_its_output() -> None:
    # §4.6：取樣器不 clamp，量化只在 generate.py 對像素做一次。潛空間的碼被截斷過一次
    # 就再也看不出來，所以這條在軸向 B 也一起釘住。
    x0, _ = _endpoints()
    huge = torch.full_like(x0, 50.0)
    out = euler_sample(
        _ConstantVelocity(huge), tuple(x0.shape), torch.arange(x0.shape[0]),
        steps=10, w=1.0,
        generator=torch.Generator().manual_seed(0), device="cpu", x_init=x0,
    )
    assert out.abs().max() > 10.0


def test_euler_draws_x0_from_the_generator_when_x_init_is_absent() -> None:
    x0, _ = _endpoints()
    shape = tuple(x0.shape)
    labels = torch.arange(x0.shape[0])
    velocity = torch.zeros(shape, dtype=torch.float32)

    def run(seed: int) -> torch.Tensor:
        return euler_sample(
            _ConstantVelocity(velocity), shape, labels,
            steps=3, w=1.0,
            generator=torch.Generator().manual_seed(seed), device="cpu",
        )

    # 速度為 0，所以輸出就是抽出來的 x_0 本身：同種子相同、不同種子不同。
    assert torch.equal(run(0), run(0))
    assert not torch.equal(run(0), run(1))


def test_euler_rejects_bad_arguments() -> None:
    x0, x1 = _endpoints()
    model = _ConstantVelocity(x1 - x0)
    g = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError, match="步數"):
        euler_sample(model, tuple(x0.shape), torch.arange(3), steps=0, w=1.0, generator=g, device="cpu")
    with pytest.raises(ValueError, match="批次"):
        euler_sample(
            model, tuple(x0.shape), torch.arange(2), steps=3, w=1.0,
            generator=g, device="cpu", x_init=x0,
        )


# --------------------------------------------------------------------------------------
# 損失
# --------------------------------------------------------------------------------------


class _Oracle:
    """從 (x_t, t) 反解真實速度：u = x_1 − x_0 = (x_1 − x_t) / (1 − t)。

    它只拿得到模型拿得到的東西（x_t 與被縮放過的 t）加上 x_1，所以它同時檢查了
    路徑公式、目標的正負號、以及 t 的縮放倍率——三者任何一處寫錯，它都算不出真值。
    """

    null_label_index = 10

    def __init__(self, x1: torch.Tensor) -> None:
        self.x1 = x1

    def __call__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        t_unit = (t / TIME_SCALE).view(-1, *([1] * (x.dim() - 1)))
        return (self.x1 - x) / (1.0 - t_unit)


def test_loss_is_zero_at_the_true_velocity() -> None:
    _, x1 = _endpoints(n=16, seed=3)
    loss = flow_loss(_Oracle(x1), x1, torch.arange(16) % 10, torch.Generator().manual_seed(7))
    assert float(loss) < 1e-12, "在真速度上損失必須是 0（§5 Phase 4 任務 1）"


def test_loss_is_positive_at_the_negated_velocity() -> None:
    # 守門：正負號寫反的實作會讓上一條測試也通過，如果 oracle 跟著反。
    _, x1 = _endpoints(n=16, seed=3)

    class _Negated(_Oracle):
        def __call__(self, x, t, y):  # noqa: ANN001, ANN204
            return -super().__call__(x, t, y)

    loss = flow_loss(_Negated(x1), x1, torch.arange(16) % 10, torch.Generator().manual_seed(7))
    assert float(loss) > 1.0


def test_loss_builds_the_path_from_the_generator_draws_in_order() -> None:
    """重放 RNG，逐項比對 x_t、目標與時間輸入。

    這條把 `_Oracle` 那條測到的三件事拆開來各自定位：oracle 只會說「有一處錯了」，
    這裡會說「錯在哪一處」。順序本身也是規格的一部分——x_0 先抽、t 後抽，
    換了順序會讓同一個訓練種子跑出不同的軌跡。
    """
    _, x1 = _endpoints(n=5, seed=11)
    labels = torch.arange(5) % 10
    seen: dict[str, torch.Tensor] = {}

    class _Recorder:
        null_label_index = 10

        def __call__(self, x, t, y):  # noqa: ANN001, ANN204
            seen["x_t"], seen["t"] = x.clone(), t.clone()
            return torch.zeros_like(x)

    flow_loss(_Recorder(), x1, labels, torch.Generator().manual_seed(4))

    replay = torch.Generator().manual_seed(4)
    x0 = torch.randn(x1.shape, generator=replay, dtype=x1.dtype)
    t = torch.rand(5, generator=replay, dtype=x1.dtype)

    assert torch.allclose(seen["t"] / TIME_SCALE, t), "t 必須以 t·1000 送進嵌入（§4.6）"
    assert (t >= 0).all() and (t < 1).all(), "t ~ U[0, 1)"
    assert len(torch.unique(t)) == 5, "t 是逐樣本抽的，不是整批共用一個"

    tb = t.view(-1, 1, 1, 1)
    assert torch.allclose(seen["x_t"], (1.0 - tb) * x0 + tb * x1)

    # 目標：損失在真速度上為 0，等價於目標就是 x_1 − x_0。
    zero = flow_loss(_ConstantVelocity(x1 - x0), x1, labels, torch.Generator().manual_seed(4))
    assert float(zero) < 1e-24


def test_loss_is_deterministic_given_the_same_generator_seed() -> None:
    _, x1 = _endpoints(n=8, seed=5)
    labels = torch.arange(8) % 10

    class _Linear:
        null_label_index = 10

        def __call__(self, x, t, y):  # noqa: ANN001, ANN204
            return 0.3 * x

    a = flow_loss(_Linear(), x1, labels, torch.Generator().manual_seed(1))
    b = flow_loss(_Linear(), x1, labels, torch.Generator().manual_seed(1))
    c = flow_loss(_Linear(), x1, labels, torch.Generator().manual_seed(2))
    assert float(a) == float(b)
    assert float(a) != float(c)


# --------------------------------------------------------------------------------------
# Heun（Phase 17，plan.md §4.6）
# --------------------------------------------------------------------------------------
#
# 上面的 `_Oracle` 在 t = 1 會除以零，而 Heun 最後一步的修正正好在 t = 1 取速度，所以這裡用自己的解析速度場。


class _Field:
    """解析的速度場 v(x, t)，t 以 [0, 1] 計；記下每次呼叫的時間與看到的列數。"""

    null_label_index = 10

    def __init__(self, fn) -> None:  # noqa: ANN001
        self.fn = fn
        self.calls = 0
        self.rows = 0
        self.times: list[float] = []

    def __call__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        self.rows += x.shape[0]
        self.times.append(float(t.reshape(-1)[0]))
        unit = (t.double() / TIME_SCALE).view(-1, *([1] * (x.dim() - 1)))
        return self.fn(x.double(), unit).to(x.dtype)


_SHAPE = (4, 1, 2, 2)
_LABELS = torch.arange(4)


def _run(sampler, field: _Field, steps: int, w: float = 1.0, seed: int = 7) -> torch.Tensor:  # noqa: ANN001
    return sampler(field, _SHAPE, _LABELS, steps=steps, w=w, generator=torch.Generator().manual_seed(seed), device="cpu")


def _x0(seed: int = 7) -> torch.Tensor:
    return torch.randn(_SHAPE, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("steps", [1, 3, 8])
def test_heun_is_exact_where_the_velocity_is_linear_in_time_and_euler_is_not(steps: int) -> None:
    """v = a + b·t：真解是 x_0 + a + b/2。梯形法則對 t 的一次式沒有誤差，Euler 在每一步的起點取值，少算 b/(2N)。"""
    a, b = 0.7, 3.0
    exact = _x0() + a + b / 2
    heun = _run(heun_sample, _Field(lambda x, t: (a + b * t).expand_as(x)), steps)
    euler = _run(euler_sample, _Field(lambda x, t: (a + b * t).expand_as(x)), steps)
    assert torch.allclose(heun, exact, atol=1e-5)
    assert torch.allclose(euler - exact, torch.full(_SHAPE, -b / (2 * steps)), atol=1e-5)


def test_heun_is_second_order_where_the_velocity_is_linear_in_x() -> None:
    """v = λx：Heun 每一步乘 1 + λh + (λh)²/2，所以 N 步的結果有閉合式；步長減半，對真解 e^λ·x_0 的誤差約變四分之一。"""
    lam = -1.5
    x0 = _x0().double()

    def error(sampler, steps: int) -> float:  # noqa: ANN001
        return float((_run(sampler, _Field(lambda x, t: lam * x), steps).double() - math.exp(lam) * x0).abs().max())

    steps = 8
    h = 1.0 / steps
    closed_form = (1 + lam * h + (lam * h) ** 2 / 2) ** steps * x0
    assert torch.allclose(_run(heun_sample, _Field(lambda x, t: lam * x), steps).double(), closed_form, atol=1e-5)
    heun = [error(heun_sample, n) for n in (8, 16, 32)]
    euler = [error(euler_sample, n) for n in (8, 16, 32)]
    assert 3.5 < heun[0] / heun[1] < 4.6 and 3.5 < heun[1] / heun[2] < 4.6  # 二階
    assert 1.8 < euler[0] / euler[1] < 2.2  # 一階
    assert heun[0] < euler[2]  # 8 步的 Heun 已經比 32 步的 Euler 準


@pytest.mark.parametrize("w", [1.0, 2.0])
def test_heun_calls_the_network_twice_per_step_and_its_cell_says_so(w: float) -> None:
    """N 步是 2N 次呼叫（最後一步也做修正），w ≠ 1 時每次呼叫是兩倍的列；`Cell.nfe` 記的是同一個數（§4.6）。"""
    steps = 5
    field = _Field(lambda x, t: 0.0 * x)
    _run(heun_sample, field, steps, w=w)
    assert field.calls == 2 * steps
    rows_per_image = field.rows / _SHAPE[0]
    assert rows_per_image == Cell("fm_unet_pixel", "heun", steps, w, 0).nfe
    # 相同 NFE 的 Euler 是兩倍的步數
    assert Cell("fm_unet_pixel", "euler", 2 * steps, w, 0).nfe == rows_per_image
    # 時間：每一步的兩端；最後一次恰好是 t = 1（訓練區間的閉端），不是 1 的另一邊
    expected = [k / steps * TIME_SCALE for step in range(steps) for k in (step, step + 1)]
    assert field.times == pytest.approx(expected)
    assert field.times[-1] == TIME_SCALE


def test_heun_starts_from_the_same_noise_as_euler() -> None:
    """零速度場下兩個取樣器回傳的就是 x_0：同一個種子給同一批雜訊，而且除了 x_0 之外不再消耗 generator。"""
    zero = lambda x, t: 0.0 * x  # noqa: E731
    g_heun, g_euler = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    heun = heun_sample(_Field(zero), _SHAPE, _LABELS, steps=4, w=2.0, generator=g_heun, device="cpu")
    euler = euler_sample(_Field(zero), _SHAPE, _LABELS, steps=8, w=2.0, generator=g_euler, device="cpu")
    assert torch.equal(heun, euler)
    assert torch.equal(torch.randn(3, generator=g_heun), torch.randn(3, generator=g_euler))


def test_heun_reports_completed_steps_and_rejects_bad_arguments() -> None:
    seen: list[int] = []
    heun_sample(_Field(lambda x, t: 0.0 * x), _SHAPE, _LABELS, steps=3, w=1.0, generator=torch.Generator().manual_seed(0),
                device="cpu", on_step=lambda k, x: seen.append(k))
    assert seen == [1, 2, 3]
    with pytest.raises(ValueError):
        _run(heun_sample, _Field(lambda x, t: 0.0 * x), 0)
    with pytest.raises(ValueError):
        heun_sample(_Field(lambda x, t: 0.0 * x), _SHAPE, torch.arange(3), steps=2, w=1.0,
                    generator=torch.Generator().manual_seed(0), device="cpu", x_init=torch.zeros(_SHAPE))


# --------------------------------------------------------------------------------------
# 中點法（Phase 17 的備案，plan.md §4.6）
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("steps", [1, 3, 8])
def test_midpoint_is_exact_where_the_velocity_is_linear_in_time(steps: int) -> None:
    """v = a + b·t：中點法則對 t 的一次式沒有誤差，與 Heun 的梯形法則一樣。"""
    a, b = 0.7, 3.0
    result = _run(midpoint_sample, _Field(lambda x, t: (a + b * t).expand_as(x)), steps)
    assert torch.allclose(result, _x0() + a + b / 2, atol=1e-5)


def test_midpoint_is_second_order_and_never_looks_at_the_end_of_the_path() -> None:
    """v = λx 時每一步乘 1 + λh + (λh)²/2（與 Heun 同一個多項式）；第二次取速度在每一步的中間，最大的 t 是 1 − h/2。"""
    lam, steps = -1.5, 8
    h = 1.0 / steps
    x0 = _x0().double()
    result = _run(midpoint_sample, _Field(lambda x, t: lam * x), steps).double()
    assert torch.allclose(result, (1 + lam * h + (lam * h) ** 2 / 2) ** steps * x0, atol=1e-5)
    errors = [float((_run(midpoint_sample, _Field(lambda x, t: lam * x), n).double() - math.exp(lam) * x0).abs().max()) for n in (8, 16, 32)]
    assert 3.5 < errors[0] / errors[1] < 4.6 and 3.5 < errors[1] / errors[2] < 4.6

    for w in (1.0, 2.0):
        field = _Field(lambda x, t: 0.0 * x)
        _run(midpoint_sample, field, 5, w=w)
        assert field.calls == 10 and field.rows / _SHAPE[0] == Cell("fm_unet_pixel", "midpoint", 5, w, 0).nfe
        assert field.rows / _SHAPE[0] == Cell("fm_unet_pixel", "heun", 5, w, 0).nfe == Cell("fm_unet_pixel", "euler", 10, w, 0).nfe
        assert field.times == pytest.approx([k / 10 * TIME_SCALE for k in range(10)])
        assert max(field.times) == pytest.approx(0.9 * TIME_SCALE) and max(field.times) < TIME_SCALE


def test_midpoint_starts_from_the_same_noise_as_euler() -> None:
    zero = lambda x, t: 0.0 * x  # noqa: E731
    g_mid, g_euler = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    mid = midpoint_sample(_Field(zero), _SHAPE, _LABELS, steps=4, w=2.0, generator=g_mid, device="cpu")
    euler = euler_sample(_Field(zero), _SHAPE, _LABELS, steps=8, w=2.0, generator=g_euler, device="cpu")
    assert torch.equal(mid, euler)
    assert torch.equal(torch.randn(3, generator=g_mid), torch.randn(3, generator=g_euler))
    seen: list[int] = []
    midpoint_sample(_Field(zero), _SHAPE, _LABELS, steps=3, w=1.0, generator=torch.Generator().manual_seed(0), device="cpu",
                    on_step=lambda k, x: seen.append(k))
    assert seen == [1, 2, 3]
    with pytest.raises(ValueError):
        _run(midpoint_sample, _Field(zero), 0)


@pytest.mark.parametrize("steps", [2, 5])
def test_the_end_of_the_path_is_stiff_and_only_heun_evaluates_there(steps: int) -> None:
    """為什麼 Heun 在少步數時差：路徑終點的速度場不是平滑的（CHANGELOG 2026-10-06-02）。

    理想的去噪器 D 之下，速度場是 (D − x)/(1 − t)：殘留的雜訊隨 1 − t 線性衰減，對 x 的依賴在 t → 1 無限變硬。
    在 t = 1 本身，一張沒有雜訊的影像對應的邊際速度是 x（x_0 與它無關）——訓練好的網路在那裡回傳的也接近這個值，
    而不是軌跡的斜率 D − x_0。Euler 與中點法從不在 t = 1 取速度，對這個模型都精確地落在 D；
    Heun 最後一步的修正取到 t = 1 的那個值，結果是 D + (h/2)·x_0：影像裡留下與步長成正比的初始雜訊。
    """
    target = torch.full(_SHAPE, 0.3, dtype=torch.float64)

    def field(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.where(t >= 1.0, x, (target - x) / (1.0 - t).clamp_min(1e-12))

    x0 = _x0().double()
    assert torch.allclose(_run(euler_sample, _Field(field), steps).double(), target, atol=1e-5)
    assert torch.allclose(_run(midpoint_sample, _Field(field), steps).double(), target, atol=1e-5)
    heun = _run(heun_sample, _Field(field), steps).double()
    assert torch.allclose(heun, target + (0.5 / steps) * x0, atol=1e-5)
    assert not torch.allclose(heun, target, atol=1e-3)
