# DDIM 取樣器的測試（plan.md §4.6、§5 Phase 1F 任務 1）。
"""DDIM 的正確性完全靠一個恆等式：η = 1 且走完整序列時，它必須化簡回 DDPM 的祖先取樣。

這件事值得單獨測，因為 DDIM 沿用的是基準 DDPM 的權重。如果係數寫錯，模型不會抱怨、
形狀也全對，只會生出比較糊的數字——而「DDIM 50 步比祖先 1000 步差一點」本來就是
預期中的結果，於是一個真正的錯誤會被誤讀成軸向 A 的結論。恆等式讓這條路被堵死。
"""

from __future__ import annotations

import pytest
import torch

from genlab.config import ScheduleConfig
from genlab.diffusion.ddim import ddim_coefficients, ddim_sample, ddim_timesteps
from genlab.diffusion.ddpm import ancestral_sample
from genlab.diffusion.schedule import NoiseSchedule


class _StubModel:
    """與 x 線性相關的假模型：讓整條軌跡良態，兩條路徑的差異只來自係數本身。"""

    null_label_index = 10

    def __call__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return 0.1 * x + 0.01 * t.reshape(-1, 1, 1, 1).to(x.dtype)


# --------------------------------------------------------------------------------------
# 時間步子序列
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("steps", [10, 20, 50, 100])
def test_subsequence_is_unique_descending_and_starts_at_T_minus_1(steps: int) -> None:
    seq = ddim_timesteps(1000, steps)
    assert len(seq) == len(set(seq)), "時間步必須去重"
    assert seq == sorted(seq, reverse=True), "時間步必須遞減"
    assert seq[0] == 999
    assert seq[-1] == 0


def test_last_pair_maps_to_alpha_prev_one() -> None:
    # 序列以 0 結尾，而 ᾱ_{−1} = 1，所以最後一步直接落到完全去噪的 x_0（§4.6）。
    schedule = NoiseSchedule()
    seq = ddim_timesteps(schedule.num_timesteps, 50)
    assert seq[-1] == 0
    assert float(schedule.alphas_cumprod_prev[seq[-1]]) == 1.0


def test_subsequence_deduplicates_when_steps_approach_T() -> None:
    # steps = T 時等距點就是每一個整數，長度剛好 T；不去重的版本在此仍會通過，
    # 所以另外用一個會撞點的情形來抓。
    assert ddim_timesteps(50, 50) == list(range(49, -1, -1))
    seq = ddim_timesteps(10, 9)
    assert len(seq) == len(set(seq))
    assert seq == sorted(seq, reverse=True)


def test_subsequence_rejects_out_of_range_steps() -> None:
    with pytest.raises(ValueError):
        ddim_timesteps(50, 0)
    with pytest.raises(ValueError):
        ddim_timesteps(50, 51)


# --------------------------------------------------------------------------------------
# η = 1 的恆等式：DDIM 必須化簡回 DDPM
# --------------------------------------------------------------------------------------


def test_eta_one_sigma_equals_sqrt_posterior_variance() -> None:
    """σ_t 必須等於 √β̃_t。

    容差用 1e-3 而不是機器精度，原因是排程把 ᾱ 存成 float32，而 σ 的式子裡有
    `1 − ᾱ_t/ᾱ_prev`——那是兩個接近 1 的數相減，t 小的時候差值只有 β_t ≈ 1e-4 量級，
    float32 的捨入在此被放得很大。全時間步掃過的實測最大相對誤差是 6.8e-5（在 t = 5），
    而真正寫錯公式（例如把 ᾱ_t 與 ᾱ_prev 交換）會直接得到 NaN 或 O(1) 的差，
    所以這個容差仍然抓得住任何實質錯誤。協定只用 η = 0，σ 恆為 0，不影響任何結果。
    """
    schedule = NoiseSchedule()
    for t in [1, 5, 7, 123, 500, 999]:
        _, _, sigma = ddim_coefficients(
            schedule.alphas_cumprod[t], schedule.alphas_cumprod_prev[t], eta=1.0
        )
        expected = float(schedule.posterior_variance[t]) ** 0.5
        assert float(sigma) == pytest.approx(expected, rel=1e-3)


def test_eta_one_mean_equals_ddpm_posterior_mean() -> None:
    """對隨機的 x_t、ε̂ 與 t，DDIM 的均值必須逐元素等於 DDPM 的後驗均值。"""
    schedule = NoiseSchedule()
    torch.manual_seed(0)
    for step in [1, 7, 123, 500, 999]:
        x_t = torch.randn(4, 1, 8, 8)
        eps = torch.randn(4, 1, 8, 8)
        t = torch.full((4,), step, dtype=torch.int64)

        x0_hat = schedule.predict_x0_from_eps(x_t, t, eps)
        prev_sqrt, direction, _ = ddim_coefficients(
            schedule.alphas_cumprod[step], schedule.alphas_cumprod_prev[step], eta=1.0
        )
        ddim_mean = prev_sqrt.float() * x0_hat + direction.float() * eps

        ddpm_mean, _ = schedule.posterior(x0_hat, x_t, t)
        assert torch.allclose(ddim_mean, ddpm_mean, rtol=1e-4, atol=1e-5)


def test_eta_one_full_sequence_reproduces_ancestral_sampling() -> None:
    """整條軌跡的比對：同一組雜訊下，η = 1 的 DDIM 與祖先取樣必須走出同一條路徑。

    這是上面兩個係數測試的積分版本，也順帶確認雜訊是在同樣的步驟被抽出的——
    若某一步多抽或少抽一次，後面每一步的雜訊都會錯位。
    """
    schedule = NoiseSchedule(ScheduleConfig.for_timesteps(50))
    model = _StubModel()
    labels = torch.arange(4) % 10
    x_init = torch.randn(4, 1, 8, 8)

    g1 = torch.Generator().manual_seed(1234)
    g2 = torch.Generator().manual_seed(1234)

    out_ddim = ddim_sample(
        model, schedule, (4, 1, 8, 8), labels,
        steps=schedule.num_timesteps, w=1.0, eta=1.0,
        generator=g1, device="cpu", x_init=x_init,
    )
    out_ancestral = ancestral_sample(
        model, schedule, (4, 1, 8, 8), labels,
        w=1.0, generator=g2, device="cpu", x_init=x_init,
    )
    assert torch.allclose(out_ddim, out_ancestral, rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------------------------
# η = 0：確定性
# --------------------------------------------------------------------------------------


def test_eta_zero_is_deterministic() -> None:
    """同一個種子必須給出完全相同的影像——V10 的內插圖只有在這件事成立時才有意義。"""
    schedule = NoiseSchedule(ScheduleConfig.for_timesteps(50))
    model = _StubModel()
    labels = torch.arange(4) % 10

    outs = []
    for _ in range(2):
        g = torch.Generator().manual_seed(7)
        outs.append(
            ddim_sample(
                model, schedule, (4, 1, 8, 8), labels,
                steps=10, w=1.0, generator=g, device="cpu",
            )
        )
    assert torch.equal(outs[0], outs[1])


def test_eta_zero_draws_no_noise_after_the_initial_state() -> None:
    # 給定 x_init 後 η = 0 完全不碰 generator：兩個處於不同狀態的 generator 必須同結果。
    schedule = NoiseSchedule(ScheduleConfig.for_timesteps(50))
    model = _StubModel()
    labels = torch.arange(4) % 10
    x_init = torch.randn(4, 1, 8, 8)

    g1 = torch.Generator().manual_seed(1)
    g2 = torch.Generator().manual_seed(999)
    kwargs = dict(steps=10, w=1.0, device="cpu", x_init=x_init)
    a = ddim_sample(model, schedule, (4, 1, 8, 8), labels, generator=g1, **kwargs)
    b = ddim_sample(model, schedule, (4, 1, 8, 8), labels, generator=g2, **kwargs)
    assert torch.equal(a, b)


# --------------------------------------------------------------------------------------
# 介面
# --------------------------------------------------------------------------------------


def test_sample_shape_and_label_count_validation() -> None:
    schedule = NoiseSchedule(ScheduleConfig.for_timesteps(50))
    model = _StubModel()
    g = torch.Generator().manual_seed(0)

    out = ddim_sample(
        model, schedule, (3, 1, 8, 8), torch.arange(3), steps=10, w=2.0, generator=g, device="cpu"
    )
    assert out.shape == (3, 1, 8, 8)

    with pytest.raises(ValueError):
        ddim_sample(
            model, schedule, (3, 1, 8, 8), torch.arange(2),
            steps=10, w=1.0, generator=g, device="cpu", x_init=torch.randn(3, 1, 8, 8),
        )


def test_sample_does_not_clamp_its_output() -> None:
    """§4.6：取樣器不 clamp。潛空間的座標本來就會超出 [-1, 1]，截斷會毀掉軸向 C。"""

    class _BigModel:
        null_label_index = 10

        def __call__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.full_like(x, -50.0)

    schedule = NoiseSchedule(ScheduleConfig.for_timesteps(50))
    g = torch.Generator().manual_seed(0)
    out = ddim_sample(
        _BigModel(), schedule, (2, 1, 4, 4), torch.arange(2),
        steps=10, w=1.0, generator=g, device="cpu",
    )
    assert float(out.abs().max()) > 1.0
