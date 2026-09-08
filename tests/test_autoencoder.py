# 自編碼器的測試（plan.md §4.4、§5 Phase 3 任務 1）。
"""KL 的封閉式與形狀是這裡的兩個重點。

KL 寫錯不會讓訓練失敗，只會讓潛碼的尺度偏掉——而擴散的雜訊排程假設目標大致是
各向同性的，尺度偏了之後表現出來是「軸向 C 就是比較差」，看不出是第一階段的問題。
所以拿 μ = 0、log σ² = 0 這個 KL 必須恰為 0 的點，以及一個手算得出來的隨機例子來釘。
"""

from __future__ import annotations

import pytest
import torch

from genlab.config import AEConfig
from genlab.nn.autoencoder import Autoencoder, ae_loss, kl_divergence


# --------------------------------------------------------------------------------------
# 形狀
# --------------------------------------------------------------------------------------


def test_encode_and_decode_shapes_match_the_protocol() -> None:
    """§4.4：潛碼是 z_ch = 4 的 7×7，每張影像 196 個數。"""
    model = Autoencoder(AEConfig())
    x = torch.randn(3, 1, 28, 28)
    mu, logvar = model.encode(x)
    assert mu.shape == (3, 4, 7, 7)
    assert logvar.shape == (3, 4, 7, 7)
    assert mu.numel() // 3 == 196

    recon = model.decode(mu)
    assert recon.shape == x.shape


def test_forward_returns_reconstruction_and_moments() -> None:
    model = Autoencoder(AEConfig())
    x = torch.randn(2, 1, 28, 28)
    recon, mu, logvar = model(x)
    assert recon.shape == x.shape
    assert mu.shape == logvar.shape == (2, 4, 7, 7)


def test_a_smaller_configuration_still_works() -> None:
    # smoke profile 用 (8, 16, 32)，所以這條路徑必須通。
    model = Autoencoder(AEConfig(channels=(8, 16, 32)))
    recon, mu, _ = model(torch.randn(2, 1, 28, 28))
    assert recon.shape == (2, 1, 28, 28)
    assert mu.shape == (2, 4, 7, 7)


def test_decoder_output_is_linear_and_can_leave_minus_one_one() -> None:
    """最後一層沒有 tanh（§4.4）。

    有 tanh 的話輸出永遠落在 [-1, 1]，這條斷言就永遠成立而測不出東西；
    真正的理由是 tanh 會在飽和區把梯度壓掉，而值域本來就由 MSE 自己拉住。
    """
    model = Autoencoder(AEConfig())
    with torch.no_grad():
        for p in model.decoder.to_image.parameters():
            p.mul_(50.0)
        out = model.decode(torch.randn(4, 4, 7, 7) * 5.0)
    assert float(out.abs().max()) > 1.0


# --------------------------------------------------------------------------------------
# KL
# --------------------------------------------------------------------------------------


def test_kl_is_zero_when_the_posterior_equals_the_prior() -> None:
    """μ = 0、log σ² = 0 就是 N(0, I) 本身，KL 必須恰為 0。"""
    mu = torch.zeros(5, 4, 7, 7)
    logvar = torch.zeros(5, 4, 7, 7)
    kl = kl_divergence(mu, logvar)
    assert kl.shape == (5,)
    assert torch.allclose(kl, torch.zeros(5), atol=1e-12)


def test_kl_matches_a_hand_computation() -> None:
    """封閉式 0.5·Σ(μ² + σ² − 1 − log σ²)，用一個手算得出來的例子比對。"""
    mu = torch.tensor([[1.0, -2.0]])
    logvar = torch.tensor([[0.0, torch.log(torch.tensor(4.0)).item()]])
    # 第一項：0.5·(1 + 1 − 1 − 0)          = 0.5
    # 第二項：0.5·(4 + 4 − 1 − ln 4)       = 0.5·(7 − 1.3862944) = 2.8068528
    expected = 0.5 + 0.5 * (4.0 + 4.0 - 1.0 - float(torch.log(torch.tensor(4.0))))
    assert float(kl_divergence(mu, logvar)[0]) == pytest.approx(expected, rel=1e-6)


def test_kl_is_always_non_negative() -> None:
    torch.manual_seed(0)
    kl = kl_divergence(torch.randn(64, 4, 7, 7), torch.randn(64, 4, 7, 7))
    assert bool((kl >= 0).all())


# --------------------------------------------------------------------------------------
# 重參數化與損失
# --------------------------------------------------------------------------------------


def test_reparameterise_is_deterministic_for_the_same_generator() -> None:
    mu = torch.zeros(4, 4, 7, 7)
    logvar = torch.zeros(4, 4, 7, 7)
    a = Autoencoder.reparameterise(mu, logvar, torch.Generator().manual_seed(0))
    b = Autoencoder.reparameterise(mu, logvar, torch.Generator().manual_seed(0))
    assert torch.equal(a, b)


def test_reparameterise_has_the_requested_mean_and_std() -> None:
    """z = μ + σ·ε，所以樣本的均值是 μ、標準差是 σ。"""
    mu = torch.full((20000, 2), 3.0)
    logvar = torch.full((20000, 2), float(torch.log(torch.tensor(4.0))))  # σ = 2
    z = Autoencoder.reparameterise(mu, logvar, torch.Generator().manual_seed(0))
    assert float(z.mean()) == pytest.approx(3.0, abs=0.05)
    assert float(z.std()) == pytest.approx(2.0, abs=0.05)


def test_loss_sums_pixels_and_latent_dims_then_averages_over_the_batch() -> None:
    """§4.4 的慣例：像素加總、潛碼加總、批次平均。

    改成「像素平均」只差一個 784 倍的常數，但 β_kl = 1e-4 是 protocol constant，
    它只有在這個慣例下才是那個意思——換了慣例等於偷偷把 KL 的權重乘了 784 倍。
    """
    recon = torch.zeros(2, 1, 4, 4)
    target = torch.ones(2, 1, 4, 4)
    mu = torch.zeros(2, 4)
    logvar = torch.zeros(2, 4)
    loss, parts = ae_loss(recon, target, mu, logvar, beta_kl=1e-4)
    # 每張影像 16 個像素、每個差 1 → MSE 加總是 16；KL 為 0。
    assert parts["mse"] == pytest.approx(16.0)
    assert parts["kl"] == pytest.approx(0.0)
    assert float(loss) == pytest.approx(16.0)


def test_loss_includes_the_kl_term_weighted_by_beta() -> None:
    recon = torch.zeros(1, 1, 2, 2)
    target = torch.zeros(1, 1, 2, 2)
    mu = torch.tensor([[1.0, -2.0]])
    logvar = torch.tensor([[0.0, float(torch.log(torch.tensor(4.0)))]])
    kl = float(kl_divergence(mu, logvar)[0])
    loss, parts = ae_loss(recon, target, mu, logvar, beta_kl=0.5)
    assert parts["kl"] == pytest.approx(kl, rel=1e-6)
    assert float(loss) == pytest.approx(0.5 * kl, rel=1e-6)
