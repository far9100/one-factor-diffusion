# 訓練目標的內容盲地板（plan.md §4.7、§4.10 的 F6）。
"""這支測試存在的理由：地板是一個**沒有其他方式驗算**的數字。

其他參考數值都有旁證——judge 的準確率可以肉眼看樣本、FD 的地板可以拿雜訊對照。
地板不行：它是一個閉合式的期望值，算錯了只會得到另一個「看起來也很合理」的數字，
而它的用途正是給 F6 的四個面板各一把尺。一把錯的尺不會被任何下游步驟抓到。

所以這裡不比對真實資料，而是拿**解析解**釘住：兩個目標各有一個 σ² 讓積分算得出來。

- ε：地板 = ᾱσ² / (ᾱσ² + 1 − ᾱ)。σ² = 1 時化簡成 ᾱ 本身，對 t 平均就是 mean(ᾱ)。
- velocity：σ² = 1 時逐 t 化簡成 1 / (2t² − 2t + 1)，而

      ∫₀¹ dt / (2t² − 2t + 1) = ∫₋½^½ du / (2u² + ½) = arctan(2u) |₋½^½ = π/2。

兩個目標的 σ² = 0 都必須恰好是 0：常數座標上目標可以由 x_t 精確反解。
"""

from __future__ import annotations

import math

import pytest
import torch

from conftest import load_script
from genlab.config import default_profile
from genlab.diffusion.schedule import NoiseSchedule

reference = load_script("reference")


def _alphas_cumprod() -> torch.Tensor:
    return NoiseSchedule(default_profile().schedule, device="cpu").alphas_cumprod.to(torch.float64)


def _grid(points: int = reference.VELOCITY_GRID) -> torch.Tensor:
    # 與 build_floors 相同：左端點、不含 1，因為 t ~ U[0, 1)。
    return torch.linspace(0.0, 1.0, points + 1, dtype=torch.float64)[:-1]


# --------------------------------------------------------------------------------------
# ε 目標
# --------------------------------------------------------------------------------------


def test_eps_floor_at_unit_variance_is_mean_alpha_bar() -> None:
    abar = _alphas_cumprod()
    variance = torch.ones(16, dtype=torch.float64)
    assert reference.eps_floor(variance, abar) == pytest.approx(float(abar.mean()), abs=1e-6)


def test_eps_floor_at_zero_variance_is_zero() -> None:
    # 常數座標：x_t = √ᾱ·c + √(1−ᾱ)·ε，ε 可以精確解出來。
    abar = _alphas_cumprod()
    assert reference.eps_floor(torch.zeros(16, dtype=torch.float64), abar) == pytest.approx(0.0, abs=1e-6)


def test_eps_floor_averages_over_coordinates_not_over_their_variances() -> None:
    """一半常數、一半單位變異的座標，地板必須是 mean(ᾱ)/2。

    守的是一個很容易寫錯的地方：先把 σ² 平均起來再代進公式（得到 σ² = 0.5 的地板）
    與逐座標算完再平均（正確）是**不同的數字**，因為公式對 σ² 不是線性的。
    MNIST 的座標變異數分布極不均勻，兩者差得很遠。
    """
    abar = _alphas_cumprod()
    mixed = torch.cat([torch.zeros(8, dtype=torch.float64), torch.ones(8, dtype=torch.float64)])
    assert reference.eps_floor(mixed, abar) == pytest.approx(float(abar.mean()) / 2, abs=1e-6)
    # 先平均 σ² 的錯誤寫法會給出這個值，兩者必須分得開。
    wrong = reference.eps_floor(torch.full((16,), 0.5, dtype=torch.float64), abar)
    assert abs(wrong - float(abar.mean()) / 2) > 0.01


# --------------------------------------------------------------------------------------
# velocity 目標
# --------------------------------------------------------------------------------------


def test_velocity_floor_at_unit_variance_is_half_pi() -> None:
    variance = torch.ones(16, dtype=torch.float64)
    assert reference.velocity_floor(variance, _grid()) == pytest.approx(math.pi / 2, abs=1e-3)


def test_velocity_floor_at_zero_variance_is_zero() -> None:
    assert reference.velocity_floor(torch.zeros(16, dtype=torch.float64), _grid()) == pytest.approx(
        0.0, abs=1e-6
    )


@pytest.mark.parametrize("t", [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
def test_velocity_floor_per_t_matches_the_closed_form(t: float) -> None:
    # 逐 t 的閉合解，把「對 t 平均」這一步隔離掉：平均對了但逐 t 錯了的實作
    # （例如把路徑的 (1−t) 與 t 對調）在 t = 0.5 附近仍然會通過上面那條。
    variance = torch.ones(4, dtype=torch.float64)
    single = torch.tensor([t], dtype=torch.float64)
    expected = 1.0 / (2 * t**2 - 2 * t + 1)
    assert reference.velocity_floor(variance, single) == pytest.approx(expected, abs=1e-9)


def test_velocity_floor_is_not_symmetric_in_the_path_endpoints() -> None:
    """路徑對調會被抓到。

    σ² = 1 時 1/(2t²−2t+1) 對 t ↔ 1−t 是對稱的，所以那個 σ² 抓不到對調；
    用 σ² ≠ 1 才分得開。這條就是為了補上那個盲點。
    """
    variance = torch.full((4,), 0.25, dtype=torch.float64)
    low = reference.velocity_floor(variance, torch.tensor([0.2], dtype=torch.float64))
    high = reference.velocity_floor(variance, torch.tensor([0.8], dtype=torch.float64))
    assert low != pytest.approx(high, abs=1e-6)


# --------------------------------------------------------------------------------------
# 常數座標的統計
# --------------------------------------------------------------------------------------


def test_constant_fraction_counts_coordinates_below_the_threshold() -> None:
    values = torch.zeros(100, 4, dtype=torch.float64)
    values[:, 0] = torch.randn(100, dtype=torch.float64)  # 唯一有變異的座標
    stats = reference._coordinate_stats(values)
    assert stats["constant_fraction"] == pytest.approx(0.75)
    assert stats["variance"].shape == (4,)
