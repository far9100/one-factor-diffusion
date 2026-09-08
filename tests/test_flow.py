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

import pytest
import torch

from genlab.diffusion.flow import TIME_SCALE, euler_sample, flow_loss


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
