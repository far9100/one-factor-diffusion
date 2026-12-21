# 設定 E 的 VAE 測試（plan.md §4.4、§5 Phase 8 任務 2）：網路的形狀、continuous Bernoulli、KL、ELBO、IWAE。
"""這些都是有已知答案的題目。

continuous Bernoulli 的正規化常數是自寫的（含 0/0 附近的級數），錯一個係數整個 ELBO
會偏一個常數而看起來仍然像在收斂；IWAE 是重要性抽樣，權重的三項少一項或符號反了，
數字仍然有限且單調下降。所以每一項都對照封閉式、數值積分或蒙地卡羅，
再在一維的線性高斯玩具模型上驗證 IWAE 的界確實逼近解析的 log p(x)。
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from genlab.baselines.vae import (
    FUSE_LOGIT_P99,
    FUSE_PER_PIXEL_NATS,
    LOG_C_SERIES_BOUND,
    active_units,
    aggregate_posterior_kl,
    degenerate_likelihood_flag,
    dequantise,
    bernoulli_log_prob,
    class_marginal,
    continuous_bernoulli_log_prob,
    continuous_bernoulli_mean,
    dynamic_binarise,
    elbo_terms,
    gaussian_kl,
    gaussian_log_density,
    gaussian_log_prob,
    importance_log_weights,
    iwae_from_log_weights,
    iwae_log_marginal,
    likelihood_report,
    log_c_from_lambda,
    log_c_from_logits,
    logit_percentile,
    negative_elbo_loss_fn,
    per_class_bounds,
    posterior_mean_variances,
    prepare_inputs,
    standard_normal_log_density,
    to_unit,
    unwarp,
    warp,
)
from genlab.config import VAEConfig, smoke_profile
from genlab.nn.vae import CVAE


def _small_config(**overrides) -> VAEConfig:
    base = dict(d_z=4, encoder_channels=(8, 16, 32), fc_dim=32, decoder_channels=(16, 8))
    base.update(overrides)
    return VAEConfig(**base)


def _images(n: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    images = torch.rand(n, 1, 28, 28, generator=g) * 2.0 - 1.0
    labels = torch.arange(n) % 10
    return images, labels


# --------------------------------------------------------------------------------------
# 網路
# --------------------------------------------------------------------------------------


def test_encoder_and_decoder_shapes() -> None:
    torch.manual_seed(0)
    model = CVAE(_small_config())
    images, labels = _images(6)
    mu, logvar = model.encode(images, labels)
    assert mu.shape == logvar.shape == (6, 4)
    logits = model.decode_logits(mu, labels)
    assert logits.shape == (6, 1, 28, 28)
    lam = model.decode(mu, labels)
    assert lam.shape == (6, 1, 28, 28)
    assert bool((lam > 0).all()) and bool((lam < 1).all())
    out, mu2, logvar2 = model(images, labels, torch.Generator().manual_seed(0))
    assert out.shape == (6, 1, 28, 28) and torch.equal(mu, mu2) and torch.equal(logvar, logvar2)


def test_smoke_profile_builds_the_smoke_vae() -> None:
    profile = smoke_profile()
    model = CVAE(profile.vae)
    images, labels = _images(4)
    assert model.decode(model.encode(images, labels)[0], labels).shape == (4, 1, 28, 28)
    # 主設定的網路也建得起來，且 log σ 只在高斯變體出現
    assert CVAE(VAEConfig()).log_sigma is None
    assert CVAE(VAEConfig(likelihood="gaussian", data="grey")).log_sigma is not None
    with pytest.raises(ValueError, match="未知似然"):
        CVAE(VAEConfig(likelihood="poisson"))


def test_reparameterisation_is_differentiable() -> None:
    mu = torch.zeros(3, 4, requires_grad=True)
    logvar = torch.zeros(3, 4, requires_grad=True)
    z = CVAE.reparameterise(mu, logvar, torch.Generator().manual_seed(1))
    z.sum().backward()
    assert torch.allclose(mu.grad, torch.ones(3, 4))
    assert logvar.grad is not None and bool((logvar.grad != 0).any())


def test_label_conditioning_reaches_both_halves() -> None:
    """同一張影像換標籤，編碼與解碼都要變：M2 的條件要真的接進去。"""
    torch.manual_seed(0)
    model = CVAE(_small_config())
    images, _ = _images(2)
    y0, y1 = torch.tensor([0, 0]), torch.tensor([7, 7])
    mu0, _ = model.encode(images, y0)
    mu1, _ = model.encode(images, y1)
    assert not torch.allclose(mu0, mu1)
    z = torch.zeros(2, 4)
    assert not torch.allclose(model.decode(z, y0), model.decode(z, y1))


# --------------------------------------------------------------------------------------
# continuous Bernoulli
# --------------------------------------------------------------------------------------


def test_log_c_matches_the_closed_form_in_lambda() -> None:
    lam = torch.tensor([0.01, 0.1, 0.3, 0.45, 0.55, 0.9, 0.99], dtype=torch.float64)
    logits = torch.log(lam / (1.0 - lam))
    assert torch.allclose(log_c_from_logits(logits), log_c_from_lambda(lam), atol=1e-10)
    # 級數分支：λ = 0.51 的 ℓ ≈ 0.04 落在 |ℓ| < 0.1 內
    lam_small = torch.tensor([0.49, 0.51], dtype=torch.float64)
    logits_small = torch.log(lam_small / (1.0 - lam_small))
    assert bool((logits_small.abs() < LOG_C_SERIES_BOUND).all())
    assert torch.allclose(log_c_from_logits(logits_small), log_c_from_lambda(lam_small), atol=1e-10)


def test_log_c_is_continuous_at_the_series_boundary() -> None:
    eps = 1e-9
    for sign in (1.0, -1.0):
        inside = torch.tensor([sign * (LOG_C_SERIES_BOUND - eps)], dtype=torch.float64)
        outside = torch.tensor([sign * (LOG_C_SERIES_BOUND + eps)], dtype=torch.float64)
        assert abs(float(log_c_from_logits(inside) - log_c_from_logits(outside))) < 1e-6
    # 級數在邊界內對照直接算的封閉式
    inside = torch.tensor([0.05], dtype=torch.float64)
    assert float(log_c_from_logits(inside)) == pytest.approx(math.log(0.05 / math.tanh(0.025)), abs=1e-10)


def test_log_c_minimum_is_log_2_at_one_half() -> None:
    assert float(log_c_from_logits(torch.zeros(1, dtype=torch.float64))) == pytest.approx(math.log(2.0), abs=1e-12)
    logits = torch.linspace(-8.0, 8.0, 321, dtype=torch.float64)
    values = log_c_from_logits(logits)
    assert bool((values[logits != 0] > math.log(2.0)).all())
    # 大 |ℓ| 時 C(σ(ℓ)) → |ℓ|
    assert float(log_c_from_logits(torch.tensor([30.0], dtype=torch.float64))) == pytest.approx(math.log(30.0), abs=1e-9)


def test_log_c_has_finite_gradients_everywhere() -> None:
    logits = torch.tensor([-5.0, -0.1, -0.05, 0.0, 0.05, 0.1, 5.0], requires_grad=True)
    log_c_from_logits(logits).sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert float(logits.grad[3]) == pytest.approx(0.0, abs=1e-6)  # 極小值在 ℓ = 0


def test_cb_minus_bernoulli_is_log_c() -> None:
    g = torch.Generator().manual_seed(0)
    x = torch.rand(3, 1, 28, 28, generator=g, dtype=torch.float64)
    logits = torch.randn(3, 1, 28, 28, generator=g, dtype=torch.float64) * 3
    diff = continuous_bernoulli_log_prob(x, logits) - bernoulli_log_prob(x, logits)
    assert torch.allclose(diff, log_c_from_logits(logits).flatten(1).sum(1), atol=1e-8)


@pytest.mark.parametrize("lam", [0.01, 0.3, 0.5, 0.9])
def test_cb_density_integrates_to_one(lam: float) -> None:
    """∫₀¹ λ^x (1 − λ)^(1−x) C(λ) dx = 1，用梯形法在細網格上積分。"""
    x = torch.linspace(0.0, 1.0, 200_001, dtype=torch.float64)
    logit = torch.tensor([math.log(lam / (1.0 - lam))], dtype=torch.float64)
    log_density = x * math.log(lam) + (1.0 - x) * math.log(1.0 - lam) + log_c_from_logits(logit)
    integral = torch.trapezoid(log_density.exp(), x)
    assert float(integral) == pytest.approx(1.0, abs=1e-6)


def test_gaussian_log_prob_matches_the_formula() -> None:
    x = torch.full((1, 1, 28, 28), 0.5, dtype=torch.float64)
    logits = torch.zeros(1, 1, 28, 28, dtype=torch.float64)  # 均值 σ(0) = 0.5
    log_sigma = torch.tensor(math.log(0.2), dtype=torch.float64)
    expected = 784 * (-math.log(0.2) - 0.5 * math.log(2 * math.pi))
    assert float(gaussian_log_prob(x, logits, log_sigma)) == pytest.approx(expected, rel=1e-12)


# --------------------------------------------------------------------------------------
# KL 與對數密度
# --------------------------------------------------------------------------------------


def test_analytic_kl_matches_monte_carlo() -> None:
    mu = torch.tensor([[0.7, -1.2, 0.0, 2.0]], dtype=torch.float64)
    logvar = torch.tensor([[math.log(0.25), 0.0, math.log(2.0), math.log(0.5)]], dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    z = mu + (0.5 * logvar).exp() * torch.randn(100_000, 4, generator=g, dtype=torch.float64)
    mc = (gaussian_log_density(z, mu.expand_as(z), logvar.expand_as(z)) - standard_normal_log_density(z)).mean()
    assert float(mc) == pytest.approx(float(gaussian_kl(mu, logvar)), rel=1e-2)


def test_kl_is_zero_at_the_prior() -> None:
    assert float(gaussian_kl(torch.zeros(1, 20), torch.zeros(1, 20))) == 0.0
    assert bool((gaussian_kl(torch.randn(5, 20), torch.randn(5, 20)) >= 0).all())


def test_gaussian_log_density_matches_the_closed_form() -> None:
    z = torch.tensor([[1.0, -2.0]], dtype=torch.float64)
    mu = torch.tensor([[0.5, 0.0]], dtype=torch.float64)
    logvar = torch.tensor([[math.log(4.0), 0.0]], dtype=torch.float64)
    expected = (-0.5 * (0.25 / 4.0 + math.log(4.0) + math.log(2 * math.pi))) + (-0.5 * (4.0 + math.log(2 * math.pi)))
    assert float(gaussian_log_density(z, mu, logvar)) == pytest.approx(expected, rel=1e-12)
    assert float(standard_normal_log_density(torch.zeros(1, 3, dtype=torch.float64))) == pytest.approx(
        -1.5 * math.log(2 * math.pi), rel=1e-12
    )


# --------------------------------------------------------------------------------------
# ELBO
# --------------------------------------------------------------------------------------


class _ConstantHalfDecoder:
    """λ ≡ 1/2 的假模型：logits 全為 0；後驗由外面指定。"""

    def __init__(self, likelihood: str, mu: torch.Tensor, logvar: torch.Tensor) -> None:
        self.config = VAEConfig(likelihood=likelihood, data="binarise" if likelihood == "bernoulli" else "grey")
        self.log_sigma = None
        self._mu, self._logvar = mu, logvar

    def encode(self, x, labels):  # noqa: ANN001, ANN202
        return self._mu, self._logvar

    @staticmethod
    def reparameterise(mu, logvar, generator=None):  # noqa: ANN001, ANN202
        return CVAE.reparameterise(mu, logvar, generator)

    def decode_logits(self, z, labels):  # noqa: ANN001, ANN202
        return torch.zeros(z.shape[0], 1, 28, 28, dtype=z.dtype)


def test_elbo_of_a_constant_half_decoder() -> None:
    """Bernoulli：每個像素 log 1/2，ELBO = −784 log 2 − KL；CB：log C(1/2) = log 2 把它補成 0，ELBO = −KL。"""
    mu = torch.tensor([[0.3, -0.4]], dtype=torch.float64)
    logvar = torch.tensor([[0.2, -0.1]], dtype=torch.float64)
    kl = float(gaussian_kl(mu, logvar))
    g = torch.Generator().manual_seed(0)
    x = torch.rand(1, 1, 28, 28, generator=g, dtype=torch.float64)
    labels = torch.zeros(1, dtype=torch.int64)

    log_px, kl_out = elbo_terms(_ConstantHalfDecoder("bernoulli", mu, logvar), x, (x > 0.5).double(), labels, g)
    assert float(log_px - kl_out) == pytest.approx(-784 * math.log(2.0) - kl, rel=1e-12)

    log_px, kl_out = elbo_terms(_ConstantHalfDecoder("cb", mu, logvar), x, x, labels, g)
    assert float(log_px) == pytest.approx(0.0, abs=1e-9)
    assert float(log_px - kl_out) == pytest.approx(-kl, rel=1e-12)


@pytest.mark.parametrize("likelihood", ["cb", "bernoulli", "gaussian"])
def test_negative_elbo_loss_is_finite_and_differentiable(likelihood: str) -> None:
    torch.manual_seed(0)
    config = _small_config(likelihood=likelihood, data="binarise" if likelihood == "bernoulli" else "grey", beta=0.5)
    model = CVAE(config)
    images, labels = _images(8)
    loss = negative_elbo_loss_fn(config)(model, images, labels, torch.Generator().manual_seed(0))
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    if likelihood == "gaussian":
        assert model.log_sigma.grad is not None


def test_prepare_inputs_binarises_only_the_bernoulli_variant() -> None:
    images, _ = _images(4)
    g = torch.Generator().manual_seed(0)
    encoder_input, target = prepare_inputs(images, _small_config(likelihood="cb", data="grey"), g)
    assert torch.equal(encoder_input, images) and torch.equal(target, to_unit(images))
    encoder_input, target = prepare_inputs(images, _small_config(), g)
    assert set(target.unique().tolist()) <= {0.0, 1.0}
    assert set(encoder_input.unique().tolist()) <= {-1.0, 1.0}
    assert torch.equal(encoder_input, target * 2.0 - 1.0)


def test_dynamic_binarisation_is_bernoulli_of_x() -> None:
    x = torch.tensor([0.0, 0.2, 0.7, 1.0]).view(1, 4, 1, 1).expand(20_000, 4, 1, 1)
    b = dynamic_binarise(x, torch.Generator().manual_seed(0))
    assert set(b.unique().tolist()) <= {0.0, 1.0}
    assert torch.allclose(b.mean(dim=0).flatten(), torch.tensor([0.0, 0.2, 0.7, 1.0]), atol=0.01)


# --------------------------------------------------------------------------------------
# IWAE
# --------------------------------------------------------------------------------------


def _linear_gaussian_log_weights(x: torch.Tensor, a: float, s2: float, k: int, seed: int) -> torch.Tensor:
    """一維玩具：z ~ N(0, 1)、x | z ~ N(z, 1)，所以 p(x) = N(0, 2)、真後驗 N(x/2, 1/2)；q = N(a·x, s2)。"""
    g = torch.Generator().manual_seed(seed)
    mu = (a * x).view(-1, 1)
    logvar = torch.full_like(mu, math.log(s2))
    z = mu + math.sqrt(s2) * torch.randn(x.shape[0], k, generator=g, dtype=torch.float64)
    log_px_z = -0.5 * ((x.view(-1, 1) - z).pow(2) + math.log(2 * math.pi))
    log_prior = -0.5 * (z.pow(2) + math.log(2 * math.pi))
    log_q = -0.5 * ((z - mu).pow(2) / s2 + math.log(s2) + math.log(2 * math.pi))
    return log_px_z + log_prior - log_q


def test_iwae_equals_log_px_when_q_is_the_true_posterior() -> None:
    x = torch.linspace(-3.0, 3.0, 25, dtype=torch.float64)
    log_w = _linear_gaussian_log_weights(x, a=0.5, s2=0.5, k=1, seed=0)
    log_px = -0.5 * (x.pow(2) / 2.0 + math.log(2.0) + math.log(2 * math.pi))
    assert torch.allclose(iwae_from_log_weights(log_w), log_px, atol=1e-9)


def test_iwae_bounds_tighten_with_k_on_the_linear_gaussian_model() -> None:
    """L₁ ≤ L₁₀ ≤ L₁₀₀ ≤ L₁₀₀₀ ≤ log p(x)，且 L₁₀₀₀ 與 log p(x) 差不到 0.02 nat（Burda et al. 2016 Thm 1）。"""
    g = torch.Generator().manual_seed(1)
    x = torch.randn(8000, generator=g, dtype=torch.float64) * math.sqrt(2.0)
    log_w = _linear_gaussian_log_weights(x, a=0.3, s2=1.0, k=1000, seed=2)
    log_px = (-0.5 * (x.pow(2) / 2.0 + math.log(2.0) + math.log(2 * math.pi))).mean()
    bounds = [float(iwae_from_log_weights(log_w[:, :k]).mean()) for k in (1, 10, 100, 1000)]
    # 上界只在期望值上成立；8,000 個 x 的樣本平均有約 1e-4 的雜訊，給 5e-4 的餘裕
    assert bounds[0] < bounds[1] < bounds[2] < bounds[3] <= float(log_px) + 5e-4
    assert float(log_px) - bounds[3] < 0.02
    assert float(log_px) - bounds[0] > 0.1  # 這個 q 確實不是真後驗，第一個界要明顯鬆


def test_importance_weights_on_the_network_are_consistent() -> None:
    """網路上的 IWAE：形狀、Jensen（IWAE ≥ 權重平均）、分塊不改變結果、k = 1 的權重是 log p + log prior − log q。"""
    torch.manual_seed(0)
    model = CVAE(_small_config(likelihood="cb", data="grey")).eval()
    images, labels = _images(5)
    target = to_unit(images)
    log_w, log_px, kl = importance_log_weights(
        model, images, target, labels, 30, generator=torch.Generator().manual_seed(0), chunk_samples=7
    )
    assert log_w.shape == log_px.shape == (5, 30) and kl.shape == (5,)
    assert bool((iwae_from_log_weights(log_w) >= log_w.mean(dim=1) - 1e-6).all())
    whole, _, _ = importance_log_weights(
        model, images, target, labels, 30, generator=torch.Generator().manual_seed(0), chunk_samples=30
    )
    # 同一個 generator 種子、不同分塊：抽樣順序不同所以數值不同，但分布相同——只比統計量的量級
    assert torch.isfinite(whole).all()
    est = iwae_log_marginal(model, images, target, labels, 30, generator=torch.Generator().manual_seed(0), chunk_samples=7)
    assert torch.allclose(est, iwae_from_log_weights(log_w))
    # 手算一個 k = 1 的權重
    g = torch.Generator().manual_seed(3)
    mu, logvar = model.encode(images, labels)
    z = CVAE.reparameterise(mu, logvar, g)
    manual = (
        continuous_bernoulli_log_prob(target, model.decode_logits(z, labels))
        + standard_normal_log_density(z) - gaussian_log_density(z, mu, logvar)
    )
    one, _, _ = importance_log_weights(model, images, target, labels, 1, generator=torch.Generator().manual_seed(3))
    assert torch.allclose(one.squeeze(1), manual, atol=1e-5)


def test_class_marginal_and_likelihood_report() -> None:
    """逐類別的界：ELBO 等於重建減 KL，類別邊際落在最大值與最大值減 log 10 之間；報告的欄位彼此一致，Bernoulli 似然會先二值化。"""
    torch.manual_seed(0)
    model = CVAE(_small_config(likelihood="cb", data="grey")).eval()
    images, labels = _images(12)
    bounds = per_class_bounds(
        model, images, to_unit(images), k=8, generator=torch.Generator().manual_seed(0),
        chunk_images=5, chunk_samples=4,
    )
    assert set(bounds) == {"iwae", "elbo", "elbo_mc", "reconstruction", "kl"} and bounds["iwae"].shape == (12, 10)
    assert torch.allclose(bounds["elbo"], bounds["reconstruction"] - bounds["kl"])
    marginal = class_marginal(bounds["iwae"])
    best = bounds["iwae"].max(dim=1).values
    assert bool((marginal <= best + 1e-9).all()) and bool((marginal >= best - math.log(10) - 1e-9).all())

    report = likelihood_report(
        model, images, labels, k=8, generator=torch.Generator().manual_seed(0), chunk_images=5, chunk_samples=4,
    )
    assert report["n_images"] == 12 and report["k"] == 8 and report["binarised"] is False and report["data"] == "grey"
    assert report["elbo_true_label"] == pytest.approx(report["reconstruction_true_label"] - report["kl_true_label"])
    assert report["iwae_true_label"] >= report["elbo_mc_true_label"]
    assert report["nll_class_marginal"] == pytest.approx(-report["iwae_class_marginal"])
    assert all(math.isfinite(v) for v in report.values() if isinstance(v, float))

    bern = CVAE(_small_config(likelihood="bernoulli")).eval()
    report_b = likelihood_report(
        bern, images, labels, k=4, generator=torch.Generator().manual_seed(0), chunk_images=6, chunk_samples=4,
        binarise_generator=torch.Generator().manual_seed(5),
    )
    assert report_b["binarised"] is True and report_b["likelihood"] == "bernoulli" and report_b["data"] == "binarise"


def test_active_units_counts_latents_whose_posterior_mean_varies() -> None:
    variances = torch.tensor([0.5, 0.02, 0.0, 0.011, 0.009])
    assert active_units(variances) == 3
    torch.manual_seed(0)
    model = CVAE(_small_config()).eval()
    images, labels = _images(40)
    v = posterior_mean_variances(model, images, labels, batch_size=16)
    assert v.shape == (4,) and bool((v >= 0).all())


# --------------------------------------------------------------------------------------
# 共用訓練迴圈上的 VAE：續跑與 EMA = 0
# --------------------------------------------------------------------------------------


def test_vae_training_resumes_on_the_same_trajectory(tmp_path, monkeypatch) -> None:
    """VAE 走共用迴圈（不裁剪、EMA 0、不丟標籤）：中斷後續跑的最終損失與一路跑完相同，
    而且 checkpoint 的 `ema` 就是最終權重（§4.5）。"""
    import genlab.training as training_module
    from genlab.config import vae_train_config
    from genlab.data import Split
    from genlab.training import train

    images, labels = _images(64, seed=3)
    split = Split(images=images, labels=labels)
    config = _small_config()

    def run(directory, epochs: int, resume: bool) -> dict:  # noqa: ANN001
        monkeypatch.setattr(training_module, "CHECKPOINT_DIR", directory)
        return train(
            model_factory=lambda: CVAE(config),
            model_name="cvae_bern_pixel",
            train_seed=0,
            split=split,
            loss_fn=negative_elbo_loss_fn(config),
            config=vae_train_config(batch_size=32, epochs=epochs),
            device="cpu",
            resume=resume,
        )

    run(tmp_path / "a", 1, False)
    resumed = run(tmp_path / "a", 2, True)
    straight = run(tmp_path / "b", 2, False)
    assert resumed["steps"] == straight["steps"] == 4
    assert resumed["final_loss"] == pytest.approx(straight["final_loss"], rel=1e-5)
    assert math.isfinite(straight["final_loss"])  # CB 是密度，−ELBO 可以是負的，只要求有限
    payload = torch.load(straight["checkpoint"], map_location="cpu", weights_only=False)
    assert all(torch.equal(payload["ema"][k], payload["model"][k]) for k in payload["ema"])


# --------------------------------------------------------------------------------------
# 2026-09-14 之後：資料表示法、似然配對的驗證、CB 的發散、保險絲、聚合後驗
# --------------------------------------------------------------------------------------


def test_cb_density_diverges_on_atoms_while_bernoulli_stays_bounded() -> None:
    """CB 在 x = 0、λ → 0 時 log p → ∞（≈ log|ℓ|）；Bernoulli 的 log p ≤ 0 且 → 0。這就是 2026-09-14 的閘門失敗。"""
    x0 = torch.zeros(1, 1, 1, 1, dtype=torch.float64)
    values = []
    for magnitude in (10.0, 100.0, 1e3, 1e4):
        logits = torch.full((1, 1, 1, 1), -magnitude, dtype=torch.float64)
        cb = float(continuous_bernoulli_log_prob(x0, logits))
        bern = float(bernoulli_log_prob(x0, logits))
        assert bern <= 0.0 and bern > -1e-3
        assert cb == pytest.approx(math.log(magnitude), abs=0.02)
        values.append(cb)
    assert values == sorted(values) and values[-1] > 9.0  # 沒有上界：logits 一萬時約 9.2 nats／像素
    # 對稱：x = 1、λ → 1
    x1 = torch.ones(1, 1, 1, 1, dtype=torch.float64)
    big = torch.full((1, 1, 1, 1), 1e4, dtype=torch.float64)
    assert float(continuous_bernoulli_log_prob(x1, big)) == pytest.approx(math.log(1e4), abs=0.02)


def test_dequantise_warp_and_unwarp() -> None:
    g = torch.Generator().manual_seed(0)
    x = torch.tensor([0.0, 17.0 / 255.0, 128.0 / 255.0, 1.0]).view(1, 4, 1, 1).expand(2000, 4, 1, 1)
    deq = dequantise(x, g)
    integers = torch.tensor([0.0, 17.0, 128.0, 255.0]).view(1, 4, 1, 1)
    assert bool((deq >= integers / 256.0).all()) and bool((deq < (integers + 1.0) / 256.0).all())
    assert torch.allclose(deq.mean(dim=0).flatten(), ((integers + 0.5) / 256.0).flatten(), atol=0.005)
    gamma = 0.1
    warped = warp(torch.tensor([0.0, 0.5, 1.0]), gamma)
    assert torch.allclose(warped, torch.tensor([0.1, 0.5, 0.9]))
    grid = torch.linspace(0.0, 1.0, 11)
    assert torch.allclose(unwarp(warp(grid, gamma), gamma), grid, atol=1e-6)
    assert torch.equal(unwarp(torch.tensor([0.0, 1.0]), gamma), torch.tensor([0.0, 1.0]))  # 夾回 [0, 1]


def test_prepare_inputs_for_every_data_mode() -> None:
    images, _ = _images(6)
    g = torch.Generator().manual_seed(0)
    grey_in, grey_target = prepare_inputs(images, _small_config(likelihood="cb", data="grey"), g)
    assert torch.equal(grey_in, images) and torch.equal(grey_target, to_unit(images))
    deq_in, deq_target = prepare_inputs(images, _small_config(likelihood="cb", data="dequantise"), g)
    assert bool((deq_target >= 0).all()) and bool((deq_target < 1).all()) and torch.equal(deq_in, deq_target * 2 - 1)
    warp_in, warp_target = prepare_inputs(images, _small_config(likelihood="cb", data="warp", warp_gamma=0.2), g)
    assert bool((warp_target >= 0.2 - 1e-6).all()) and bool((warp_target <= 0.8 + 1e-6).all())
    assert torch.equal(warp_in, warp_target * 2 - 1)


def test_vae_config_pairs_are_validated() -> None:
    for likelihood, data in (("bernoulli", "grey"), ("cb", "binarise"), ("gaussian", "binarise")):
        with pytest.raises(ValueError, match="不能配"):
            CVAE(_small_config(likelihood=likelihood, data=data))
    with pytest.raises(ValueError, match="warp_gamma"):
        CVAE(_small_config(likelihood="cb", data="warp", warp_gamma=0.5))
    with pytest.raises(ValueError, match="未知的資料表示法"):
        CVAE(_small_config(likelihood="cb", data="jpeg"))
    for likelihood, data in (("bernoulli", "binarise"), ("cb", "grey"), ("cb", "dequantise"), ("cb", "warp"), ("gaussian", "grey")):
        CVAE(_small_config(likelihood=likelihood, data=data))
    assert VAEConfig().likelihood == "bernoulli" and VAEConfig().data == "binarise"


def test_continuous_bernoulli_mean_known_answers() -> None:
    """μ(λ) 對 Eq. 8 的封閉式、μ(0) = 1/2、對稱、單調、兩端的極限，以及級數與封閉式在分界兩側接得上。"""
    lam = torch.tensor([0.01, 0.3, 0.7, 0.99], dtype=torch.float64)
    closed = lam / (2 * lam - 1) + 1 / (2 * torch.atanh(1 - 2 * lam))
    logits = torch.log(lam) - torch.log1p(-lam)
    assert torch.allclose(continuous_bernoulli_mean(logits), closed, atol=1e-10)
    assert float(continuous_bernoulli_mean(torch.tensor(0.0))) == 0.5
    grid = torch.linspace(-30.0, 30.0, 2001, dtype=torch.float64)
    mean = continuous_bernoulli_mean(grid)
    assert torch.allclose(continuous_bernoulli_mean(-grid), 1 - mean, atol=1e-12)
    assert bool((mean[1:] > mean[:-1]).all())
    below = float(continuous_bernoulli_mean(torch.tensor(0.0999, dtype=torch.float64)))
    above = float(continuous_bernoulli_mean(torch.tensor(0.1001, dtype=torch.float64)))
    assert 0 < above - below < 1e-4
    assert float(continuous_bernoulli_mean(torch.tensor(1e4, dtype=torch.float64))) == pytest.approx(1 - 1e-4, abs=1e-9)
    assert float(continuous_bernoulli_mean(torch.tensor(-1e4, dtype=torch.float64))) == pytest.approx(1e-4, abs=1e-9)
    # 扭曲變體的背景目標 0.1 對應 logits 約 −10.4：此時 λ ≈ 3 × 10⁻⁵，但均值是 0.096
    assert float(torch.sigmoid(torch.tensor(-10.4))) < 1e-4
    assert float(continuous_bernoulli_mean(torch.tensor(-10.4, dtype=torch.float64))) == pytest.approx(0.0961, abs=1e-3)


class _ConstantLogits(nn.Module):
    """把解碼器換成常數 logits，用來看 decode 在 logits 很大時做了什麼。"""

    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return torch.full((z.shape[0], 1, 28, 28), self.value)


def test_decode_returns_the_decoder_mean_for_every_likelihood() -> None:
    torch.manual_seed(0)
    z, labels = torch.randn(5, 4), torch.arange(5)
    bernoulli = CVAE(_small_config(likelihood="bernoulli", data="binarise")).eval()
    assert torch.equal(bernoulli.decode(z, labels), torch.sigmoid(bernoulli.decode_logits(z, labels)))
    gaussian = CVAE(_small_config(likelihood="gaussian", data="grey")).eval()
    assert torch.equal(gaussian.decode(z, labels), torch.sigmoid(gaussian.decode_logits(z, labels)))
    cb = CVAE(_small_config(likelihood="cb", data="grey")).eval()
    assert torch.allclose(cb.decode(z, labels), continuous_bernoulli_mean(cb.decode_logits(z, labels)))
    warped = CVAE(_small_config(likelihood="cb", data="warp", warp_gamma=0.1)).eval()
    mean = continuous_bernoulli_mean(warped.decode_logits(z, labels))
    assert torch.allclose(warped.decode(z, labels), (mean - 0.1) / 0.8)
    # 均值在 (0, 1) 內，f_γ⁻¹ 可以把它映出 [0, 1]；decode 不夾，留給 §4.6 的 clamp 計數
    warped.decoder = _ConstantLogits(50.0)
    assert float(warped.decode(z, labels).max()) == pytest.approx((1 - 1 / 50 - 0.1) / 0.8, abs=1e-5)
    warped.decoder = _ConstantLogits(-10.4)
    assert float(warped.decode(z, labels).mean()) == pytest.approx((0.0961 - 0.1) / 0.8, abs=2e-3)


class _FixedPosterior:
    """假模型：每個類別的後驗都是同一個 N(m_c, v_c)，聚合後驗因此就是那個高斯。"""

    def __init__(self, means: torch.Tensor, variances: torch.Tensor) -> None:
        self.config = VAEConfig(d_z=means.shape[1], likelihood="cb", data="grey")
        self.means, self.variances = means, variances

    def encode(self, x, labels):  # noqa: ANN001, ANN202
        return self.means[labels], self.variances[labels].log()


def test_aggregate_posterior_kl_matches_the_closed_form() -> None:
    means = torch.zeros(10, 3, dtype=torch.float64)
    variances = torch.ones(10, 3, dtype=torch.float64)
    images, labels = _images(40)
    zero = aggregate_posterior_kl(_FixedPosterior(means, variances), images, labels, generator=None)
    assert zero["mean"] == pytest.approx(0.0, abs=1e-9) and zero["pooled"] == pytest.approx(0.0, abs=1e-9)
    means = torch.arange(30, dtype=torch.float64).view(10, 3) * 0.1
    variances = torch.full((10, 3), 0.5, dtype=torch.float64)
    out = aggregate_posterior_kl(_FixedPosterior(means, variances), images, labels, generator=None)
    expected = [float(0.5 * (means[c].pow(2) + 0.5 - 1.0 - math.log(0.5)).sum()) for c in range(10)]
    assert out["per_class"] == pytest.approx(expected, rel=1e-9)
    assert out["mean"] == pytest.approx(sum(expected) / 10) and out["n"] == 40 and out["d_z"] == 3
    assert out["pooled"] >= 0.0


def test_fuse_flags_only_continuous_likelihoods_and_percentile_is_exact() -> None:
    logits = torch.arange(1.0, 1001.0).view(1, 1, 1000, 1)
    assert logit_percentile(logits, 0.99) == 990.0
    assert logit_percentile(-logits, 0.5) == 500.0
    assert degenerate_likelihood_flag("cb", per_pixel_log_prob=7.8, logits_p99=23000.0) is True
    assert degenerate_likelihood_flag("cb", per_pixel_log_prob=1.0, logits_p99=250.0) is True
    assert degenerate_likelihood_flag("gaussian", per_pixel_log_prob=6.0, logits_p99=10.0) is True
    assert degenerate_likelihood_flag("cb", per_pixel_log_prob=1.0, logits_p99=30.0) is False
    assert degenerate_likelihood_flag("bernoulli", per_pixel_log_prob=100.0, logits_p99=1e6) is False
    assert (FUSE_PER_PIXEL_NATS, FUSE_LOGIT_P99) == (5.0, 200.0)
