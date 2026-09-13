# Phase 8 一次前向取樣器的測試：截斷常態的反 CDF、跨旋鈕值的配對、值域轉換（plan.md §4.6）。
"""配對是這些取樣器的設計重點：同一個 `gen_seed` 在不同的 τ 或 ψ 下必須給出逐張配對的樣本，
否則旋鈕曲線上的點對點差異會混進蒙地卡羅噪音。截斷用反 CDF 而不是重抽樣，正是為了這一點。
"""

from __future__ import annotations

import math

import pytest
import torch

from genlab.baselines.samplers import (
    density_sampler,
    direct_sampler,
    prior_sampler,
    truncated_normal_from_uniform,
    unit_to_signed,
)
from genlab.generate import generate_set


# --------------------------------------------------------------------------------------
# 截斷常態
# --------------------------------------------------------------------------------------


def _uniforms(n: int = 200_000, seed: int = 0) -> torch.Tensor:
    return torch.rand(n, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("psi", [0.5, 1.0, 1.5, 2.0])
def test_truncated_normal_stays_within_psi(psi: float) -> None:
    z = truncated_normal_from_uniform(_uniforms(), psi)
    assert float(z.abs().max()) <= psi
    # 截斷後的分布仍然對稱，且真的用到了整個區間
    assert abs(float(z.mean())) < 0.01
    assert float(z.abs().max()) > 0.99 * psi


def test_psi_infinity_is_the_standard_normal_inverse_cdf() -> None:
    """ψ = ∞ 走同一條式子，必須等於標準常態的反 CDF（`torch.special.ndtri`）。"""
    u = _uniforms().to(torch.float64)
    z = truncated_normal_from_uniform(u, math.inf)
    assert torch.allclose(z, torch.special.ndtri(u), atol=1e-9)
    assert abs(float(z.mean())) < 4 * 1.0 / math.sqrt(u.numel())
    assert abs(float(z.var()) - 1.0) < 4 * math.sqrt(2.0 / u.numel())


def test_truncation_at_psi_2_removes_about_4_55_percent_per_coordinate() -> None:
    """P(|Z| > 2) = 1 − erf(√2) ≈ 4.55 %：提案寫的「4.6 %」就是這個數。"""
    u = _uniforms(1_000_000)
    z_inf = truncated_normal_from_uniform(u, math.inf)
    fraction = float((z_inf.abs() > 2.0).float().mean())
    assert fraction == pytest.approx(1.0 - math.erf(2.0 / math.sqrt(2.0)), abs=1e-3)
    assert 1.0 - math.erf(2.0 / math.sqrt(2.0)) == pytest.approx(0.0455, abs=5e-4)


def test_same_u_gives_the_same_sign_and_monotone_magnitude_across_psi() -> None:
    """跨 ψ 配對的核心性質：同一個 u，符號不變、|z| 隨 ψ 單調不減。"""
    u = _uniforms(50_000)
    previous = None
    for psi in (0.5, 1.0, 1.5, 2.0, math.inf):
        z = truncated_normal_from_uniform(u, psi)
        if previous is not None:
            assert torch.equal(torch.sign(z), torch.sign(previous))
            assert bool((z.abs() >= previous.abs() - 1e-6).all())
        previous = z


def test_truncated_normal_survives_u_at_the_boundaries() -> None:
    """`torch.rand` 可以抽到恰好 0；erfinv(±1) 是 ±∞，夾住之後值必須有限。"""
    u = torch.tensor([0.0, 1.0, 0.5])
    z = truncated_normal_from_uniform(u, math.inf)
    assert torch.isfinite(z).all()
    assert float(z[2]) == pytest.approx(0.0, abs=1e-6)
    assert float(z[0]) < -5.0 and float(z[1]) > 5.0


def test_truncated_normal_rejects_a_nonpositive_threshold() -> None:
    with pytest.raises(ValueError):
        truncated_normal_from_uniform(_uniforms(10), 0.0)


# --------------------------------------------------------------------------------------
# prior／direct／density 取樣器
# --------------------------------------------------------------------------------------


def _identity_decode(z, labels):  # noqa: ANN001
    return z


def test_prior_sampler_scales_the_same_noise_by_tau() -> None:
    """τ = 0.5 的樣本恰好是 τ = 1 的一半：同一批 ε，逐張配對。"""
    sampler = prior_sampler(_identity_decode)
    labels = torch.arange(6)
    common = dict(shape=(6, 20), labels=labels, device="cpu")
    z_one = sampler(w=1.0, generator=torch.Generator().manual_seed(3), **common)
    z_half = sampler(w=0.5, generator=torch.Generator().manual_seed(3), **common)
    assert torch.equal(z_half, 0.5 * z_one)
    assert z_one.shape == (6, 20)
    with pytest.raises(ValueError):
        sampler(w=math.inf, generator=torch.Generator().manual_seed(3), **common)


def test_direct_sampler_pairs_across_psi_and_calls_the_network_once() -> None:
    calls: list[torch.Tensor] = []

    def net(z, labels):  # noqa: ANN001
        calls.append(z)
        return torch.zeros(z.shape[0], 1, 28, 28)

    sampler = direct_sampler(net)
    labels = torch.arange(8)
    out = sampler(shape=(8, 128), labels=labels, w=1.0, generator=torch.Generator().manual_seed(1), device="cpu")
    sampler(shape=(8, 128), labels=labels, w=math.inf, generator=torch.Generator().manual_seed(1), device="cpu")
    assert out.shape == (8, 1, 28, 28)
    assert len(calls) == 2
    z_trunc, z_full = calls
    assert float(z_trunc.abs().max()) <= 1.0
    assert torch.equal(torch.sign(z_trunc), torch.sign(z_full))
    assert bool((z_full.abs() >= z_trunc.abs() - 1e-6).all())


def test_direct_sampler_with_uniform_z_only_accepts_psi_infinity() -> None:
    """F0 的 z 是 U[−1, 1]，沒有截斷可言；有限的 ψ 必須報錯而不是被忽略。"""
    sampler = direct_sampler(lambda z, y: z, z_distribution="uniform")
    z = sampler(shape=(5, 100), labels=torch.arange(5), w=math.inf, generator=torch.Generator().manual_seed(0), device="cpu")
    assert float(z.min()) >= -1.0 and float(z.max()) <= 1.0
    with pytest.raises(ValueError):
        sampler(shape=(5, 100), labels=torch.arange(5), w=1.0, generator=torch.Generator().manual_seed(0), device="cpu")


def test_density_sampler_has_no_knob_and_checks_the_shape() -> None:
    class _Density:
        def sample(self, labels, *, generator):  # noqa: ANN001
            return torch.zeros(labels.shape[0], 4, 7, 7)

    sampler = density_sampler(_identity_decode, _Density())
    labels = torch.arange(3)
    z = sampler(shape=(3, 4, 7, 7), labels=labels, w=1.0, generator=torch.Generator().manual_seed(0), device="cpu")
    assert z.shape == (3, 4, 7, 7)
    with pytest.raises(ValueError):
        sampler(shape=(3, 4, 7, 7), labels=labels, w=0.7, generator=torch.Generator().manual_seed(0), device="cpu")
    with pytest.raises(ValueError):
        sampler(shape=(3, 20), labels=labels, w=1.0, generator=torch.Generator().manual_seed(0), device="cpu")


# --------------------------------------------------------------------------------------
# 值域
# --------------------------------------------------------------------------------------


def test_unit_to_signed_maps_the_endpoints_and_the_middle() -> None:
    x = torch.tensor([0.0, 0.5, 1.0])
    assert torch.equal(unit_to_signed(x), torch.tensor([-1.0, 0.0, 1.0]))


def test_sigmoid_output_through_generate_set_is_never_clipped() -> None:
    """sigmoid 模型的輸出經 `unit_to_signed` 後恰在 [−1, 1] 內：`clip_fraction` 必須是 0。"""

    class _Sigmoid:
        def __call__(self, *, shape, labels, w, generator, device):  # noqa: ANN001
            return torch.sigmoid(torch.randn((shape[0], 1, 28, 28), generator=generator, device=device) * 4)

    images, _, generation = generate_set(
        _Sigmoid(), sample_shape=(20,), n_per_class=2, batch_size=7,
        gen_seed=0, w=1.0, device="cpu", to_pixels=unit_to_signed,
    )
    assert generation["clip_fraction"] == 0.0
    assert generation["max_abs"] <= 1.0
    assert images.dtype == torch.uint8 and images.shape == (20, 1, 28, 28)
    # 兩端都用到了：全 128 的半亮度影像就是忘了轉換的症狀
    assert int(images.min()) < 20 and int(images.max()) > 235
