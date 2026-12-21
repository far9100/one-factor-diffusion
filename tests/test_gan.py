# 設定 F 與 F0 的網路、損失、正則與排程的測試（plan.md §4.4、§5 Phase 8 任務 3）。
"""Spectral norm、條件 BN、maxout 與三種損失都是自寫的，每一個都對照一個封閉式或一個可直接算的量：
σ(W̄) 對 `torch.linalg.matrix_norm(ord=2)`、CBN 對仿射 BN、hinge 與非飽和損失在指定點的值與梯度、
R1 對線性判別器的 (γ/2)‖w‖²、正交矩陣的正交正則為 0、maxout 對逐片最大值、F0 的學習率對閉式。
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from genlab.baselines.gan import (
    hinge_d_loss,
    hinge_g_loss,
    learning_rate_at,
    make_losses,
    minimax_g_loss,
    momentum_at,
    ns_d_loss,
    ns_g_loss,
    orthogonal_regularisation,
    r1_penalty,
)
from genlab.config import GANConfig, gan2014_config, smoke_profile
from genlab.nn.gan import (
    ConditionalBatchNorm2d,
    Generator,
    Maxout,
    MLPGenerator2014,
    MaxoutDiscriminator2014,
    ProjectionDiscriminator,
    SNConv2d,
    SNEmbedding,
    SNLinear,
    build_discriminator,
    build_generator,
    spectral_norm_modules,
)


def _sigma(module) -> float:  # noqa: ANN001
    w = module.weight.detach().reshape(module.weight.shape[0], -1)
    return float(torch.linalg.matrix_norm(w, ord=2))


# --------------------------------------------------------------------------------------
# Spectral norm
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["linear", "conv", "conv1x1", "embedding"])
def test_spectral_norm_estimates_the_largest_singular_value(kind: str) -> None:
    """幾輪 power iteration 之後 σ 的估計在 matrix_norm(ord=2) 的 1 % 內，正規化後的權重 σ(W̄) ≈ 1。"""
    torch.manual_seed(0)
    if kind == "linear":
        layer, x = SNLinear(24, 16), torch.randn(4, 24)
    elif kind == "conv":
        layer, x = SNConv2d(3, 8, 3, padding=1), torch.randn(4, 3, 10, 10)
    elif kind == "conv1x1":
        layer, x = SNConv2d(12, 6, 1), torch.randn(4, 12, 5, 5)
    else:
        layer, x = SNEmbedding(10, 32), torch.arange(10)
    layer.train()
    for _ in range(20):  # 每次訓練前向一輪 power iteration
        layer(x)
    exact = _sigma(layer)
    assert float(layer.sigma().detach()) == pytest.approx(exact, rel=1e-2)
    normalised = layer.normalised_weight().detach().reshape(layer.weight.shape[0], -1)
    assert float(torch.linalg.matrix_norm(normalised, ord=2)) == pytest.approx(1.0, abs=1e-2)
    if kind == "conv1x1":
        # 1×1 卷積就是逐像素的線性層：σ 與同一個矩陣當 Linear 用時相同
        linear = SNLinear(12, 6)
        with torch.no_grad():
            linear.weight.copy_(layer.weight.reshape(6, 12))
        assert _sigma(linear) == pytest.approx(exact, rel=1e-6)


def test_spectral_norm_vectors_persist_and_freeze_in_eval() -> None:
    torch.manual_seed(0)
    layer = SNLinear(8, 5)
    assert {"weight", "bias", "sn_u", "sn_v"} == set(layer.state_dict())
    layer.eval()
    u_before, v_before = layer.sn_u.clone(), layer.sn_v.clone()
    layer(torch.randn(3, 8))
    assert torch.equal(layer.sn_u, u_before) and torch.equal(layer.sn_v, v_before)
    layer.train()
    layer(torch.randn(3, 8))
    assert not torch.equal(layer.sn_u, u_before)


def test_spectral_norm_gradient_flows_through_sigma() -> None:
    """σ 不 detach：W̄ = W/σ 對 W 的梯度含 −W·∂σ/∂W / σ² 那一項，所以 W̄ 沿 W 方向的變化為 0。"""
    torch.manual_seed(0)
    layer = SNLinear(6, 4, bias=False).eval()
    (layer.normalised_weight() * layer.weight.detach()).sum().backward()
    # d/dW Σ W̄ ⊙ W₀ 在 W = W₀：Σ W̄ 對 W 的方向導數沿 W 為 0（齊次零次），梯度與 W 正交
    assert float((layer.weight.grad * layer.weight.detach()).sum()) == pytest.approx(0.0, abs=1e-4)


# --------------------------------------------------------------------------------------
# 條件 BatchNorm
# --------------------------------------------------------------------------------------


def test_conditional_batchnorm_matches_affine_batchnorm_for_a_single_class() -> None:
    torch.manual_seed(0)
    cbn = ConditionalBatchNorm2d(6, 10)
    bn = nn.BatchNorm2d(6)
    with torch.no_grad():
        cbn.gain.weight[3] = torch.linspace(-0.5, 0.5, 6)
        cbn.bias.weight[3] = torch.linspace(0.2, -0.2, 6)
        bn.weight.copy_(1.0 + cbn.gain.weight[3])
        bn.bias.copy_(cbn.bias.weight[3])
    x = torch.randn(8, 6, 5, 5)
    labels = torch.full((8,), 3)
    assert torch.allclose(cbn(x, labels), bn(x), atol=1e-6)
    # 初始（兩張表全零）等於無仿射的 BN
    fresh = ConditionalBatchNorm2d(6, 10)
    assert torch.allclose(fresh(x, labels), nn.BatchNorm2d(6, affine=False)(x), atol=1e-6)


def test_conditional_batchnorm_classes_are_independent() -> None:
    torch.manual_seed(0)
    cbn = ConditionalBatchNorm2d(4, 10).eval()
    x = torch.randn(6, 4, 3, 3)
    labels = torch.tensor([0, 1, 2, 3, 4, 5])
    before = cbn(x, labels).clone()
    with torch.no_grad():
        cbn.gain.weight[2] += 1.0
        cbn.bias.weight[2] -= 0.7
    after = cbn(x, labels)
    changed = (before != after).flatten(1).any(dim=1)
    assert changed.tolist() == [False, False, True, False, False, False]


# --------------------------------------------------------------------------------------
# 網路的形狀與初始化
# --------------------------------------------------------------------------------------


def test_generator_and_discriminator_shapes_and_ranges() -> None:
    torch.manual_seed(0)
    cfg = smoke_profile().gan
    g, d = build_generator(cfg), build_discriminator(cfg)
    assert isinstance(g, Generator) and isinstance(d, ProjectionDiscriminator)
    z = torch.randn(6, cfg.z_dim)
    labels = torch.arange(6)
    x = g(z, labels)
    assert x.shape == (6, 1, 28, 28) and bool((x.abs() < 1).all())
    assert g.output_range == "signed"
    out = d(x, labels)
    assert out.shape == (6,) and torch.isfinite(out).all()
    # 投影項真的在用標籤
    assert not torch.allclose(out, d(x, (labels + 1) % 10))


def test_concat_variant_and_no_sn_variant_build() -> None:
    torch.manual_seed(0)
    cfg = GANConfig(**{**smoke_profile().gan.__dict__, "conditioning": "concat", "spectral_norm": False})
    g, d = build_generator(cfg), build_discriminator(cfg)
    assert hasattr(g, "label_embedding") and not d.projection
    assert spectral_norm_modules(d) == []
    z, labels = torch.randn(4, cfg.z_dim), torch.arange(4)
    assert d(g(z, labels), labels).shape == (4,)
    # 主設定：D 的每一個權重層（含投影表）都做 SN
    d_main = build_discriminator(GANConfig())
    assert len(spectral_norm_modules(d_main)) == len(GANConfig().discriminator_channels) + 2


def test_dcgan_initialisation_is_normal_with_the_configured_std() -> None:
    torch.manual_seed(0)
    g = Generator(GANConfig())
    conv = g.convs[0].weight.detach()
    assert float(conv.std()) == pytest.approx(0.02, rel=0.05)
    assert float(g.fc.weight.detach().std()) == pytest.approx(0.02, rel=0.05)
    assert bool((g.fc.bias.detach() == 0).all())
    for norm in g.norms:
        assert bool((norm.gain.weight == 0).all()) and bool((norm.bias.weight == 0).all())
    # 主設定的規模：G 約 2.2 M、D 約 0.4 M（§4.4「典型尺度」）
    params_g = sum(p.numel() for p in g.parameters())
    params_d = sum(p.numel() for p in ProjectionDiscriminator(GANConfig()).parameters())
    assert 2.0e6 < params_g < 2.5e6 and 0.35e6 < params_d < 0.5e6


def test_mlp2014_networks() -> None:
    """F0 的 2014 MLP 對照：建構器選對類別、輸出在 (0, 1) 內、dropout 只在訓練模式作用，各層尺寸照原論文 §4.1。"""
    torch.manual_seed(0)
    cfg = gan2014_config()
    g, d = build_generator(cfg), build_discriminator(cfg)
    assert isinstance(g, MLPGenerator2014) and isinstance(d, MaxoutDiscriminator2014)
    assert g.output_range == "unit"
    z = torch.rand(5, cfg.z_dim) * 2 - 1
    labels = torch.arange(5)
    g.eval()
    d.eval()
    x = g(z, labels)
    assert x.shape == (5, 1, 28, 28) and bool((x > 0).all()) and bool((x < 1).all())
    assert d(x, labels).shape == (5,)
    # dropout 只在訓練模式作用：eval 兩次相同、train 兩次不同
    assert torch.equal(g(z, labels), x)
    g.train()
    torch.manual_seed(1)
    a = g(z, labels)
    torch.manual_seed(2)
    assert not torch.equal(a, g(z, labels))
    # Mirza & Osindero 2014 §4.1 的尺寸
    assert g.z_layer.out_features == 200 and g.y_layer.out_features == 1000 and g.joint.out_features == 1200
    assert d.x_layer.units == 240 and d.x_layer.pieces == 5 and d.joint.pieces == 4


def test_maxout_is_the_maximum_over_pieces() -> None:
    torch.manual_seed(0)
    layer = Maxout(3, units=2, pieces=4)
    x = torch.randn(7, 3)
    pieces = layer.linear(x).view(7, 2, 4)
    assert torch.equal(layer(x), pieces.max(dim=2).values)
    manual = torch.stack([torch.stack([pieces[i, u].max() for u in range(2)]) for i in range(7)])
    assert torch.allclose(layer(x), manual)


# --------------------------------------------------------------------------------------
# 損失
# --------------------------------------------------------------------------------------


def test_hinge_loss_values_and_gradients() -> None:
    d_real = torch.full((4,), 5.0, requires_grad=True)
    d_fake = torch.full((4,), -5.0, requires_grad=True)
    loss = hinge_d_loss(d_real, d_fake)
    loss.backward()
    assert float(loss.detach()) == 0.0
    assert bool((d_real.grad == 0).all()) and bool((d_fake.grad == 0).all())
    assert float(hinge_d_loss(torch.zeros(4), torch.zeros(4))) == 2.0
    assert float(hinge_g_loss(torch.full((4,), 3.0))) == -3.0


def test_non_saturating_and_minimax_losses_at_zero() -> None:
    zeros = torch.zeros(5)
    assert float(ns_d_loss(zeros, zeros)) == pytest.approx(2 * math.log(2.0))
    assert float(ns_g_loss(zeros)) == pytest.approx(math.log(2.0))
    assert float(minimax_g_loss(zeros)) == pytest.approx(-math.log(2.0))
    # D 很有把握時 minimax 的梯度消失、非飽和的不會（Goodfellow et al. 2014 §3）
    confident = torch.full((5,), -8.0, requires_grad=True)
    minimax_g_loss(confident).backward()
    minimax_grad = confident.grad.clone()
    confident.grad = None
    ns_g_loss(confident).backward()
    assert float(minimax_grad.abs().max()) < 1e-3 < float(confident.grad.abs().max())


def test_make_losses_dispatch() -> None:
    assert make_losses("hinge") == (hinge_d_loss, hinge_g_loss)
    assert make_losses("ns") == (ns_d_loss, ns_g_loss)
    assert make_losses("minimax") == (ns_d_loss, minimax_g_loss)
    with pytest.raises(ValueError):
        make_losses("wasserstein")


# --------------------------------------------------------------------------------------
# 正則
# --------------------------------------------------------------------------------------


def test_r1_of_a_linear_discriminator_is_half_gamma_w_squared() -> None:
    torch.manual_seed(0)
    linear = nn.Linear(784, 1)
    real = torch.randn(6, 1, 28, 28, requires_grad=True)
    d_real = linear(real.flatten(1)).squeeze(1)
    penalty = r1_penalty(d_real, real, gamma=10.0)
    assert float(penalty) == pytest.approx(5.0 * float(linear.weight.pow(2).sum()), rel=1e-5)
    # create_graph=True：懲罰項對 D 的參數可微
    penalty.backward()
    assert linear.weight.grad is not None


def test_orthogonal_regularisation_is_zero_for_orthogonal_rows() -> None:
    torch.manual_seed(0)
    q, _ = torch.linalg.qr(torch.randn(8, 8))
    layer = nn.Linear(8, 4, bias=False)
    with torch.no_grad():
        layer.weight.copy_(q[:4] * 3.0)  # 列兩兩正交，長度不必為 1（去對角線版不管長度）
    assert float(orthogonal_regularisation(layer, beta=1e-4)) == pytest.approx(0.0, abs=1e-10)
    with torch.no_grad():
        layer.weight[1] = layer.weight[0]
    assert float(orthogonal_regularisation(layer, beta=1e-4)) > 0


# --------------------------------------------------------------------------------------
# 每一步只動自己的參數
# --------------------------------------------------------------------------------------


def test_discriminator_step_and_generator_step_touch_only_their_own_parameters() -> None:
    torch.manual_seed(0)
    cfg = smoke_profile().gan
    g, d = build_generator(cfg), build_discriminator(cfg)
    opt_g = torch.optim.Adam(g.parameters(), lr=1e-3)
    opt_d = torch.optim.Adam(d.parameters(), lr=1e-3)
    d_loss_fn, g_loss_fn = make_losses(cfg.loss)
    real = torch.rand(8, 1, 28, 28) * 2 - 1
    labels = torch.arange(8) % 10
    z = torch.randn(8, cfg.z_dim)

    g_before = [p.detach().clone() for p in g.parameters()]
    d_loss = d_loss_fn(d(real, labels), d(g(z, labels).detach(), labels))
    opt_d.zero_grad(set_to_none=True)
    d_loss.backward()
    opt_d.step()
    assert all(torch.equal(a, b) for a, b in zip(g_before, g.parameters()))

    d_before = [p.detach().clone() for p in d.parameters()]
    g_loss = g_loss_fn(d(g(z, labels), labels))
    opt_g.zero_grad(set_to_none=True)
    opt_d.zero_grad(set_to_none=True)
    g_loss.backward()
    opt_g.step()
    assert all(torch.equal(a, b) for a, b in zip(d_before, d.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(g_before, g.parameters()))


# --------------------------------------------------------------------------------------
# F0 的排程
# --------------------------------------------------------------------------------------


def test_2014_learning_rate_and_momentum_schedules() -> None:
    cfg = gan2014_config()
    assert learning_rate_at(cfg, 0) == 0.1
    final = learning_rate_at(cfg, cfg.budget_updates)
    assert final == pytest.approx(0.1 * 1.00004 ** (-18720), rel=1e-9)
    assert final == pytest.approx(0.0473, abs=5e-4)  # 到不了 Mirza 的 1e-6 地板
    assert learning_rate_at(cfg, 10**9) == cfg.lr_min
    assert momentum_at(cfg, 0, cfg.budget_updates) == 0.5
    assert momentum_at(cfg, cfg.budget_updates - 1, cfg.budget_updates) == pytest.approx(0.7)
    assert momentum_at(cfg, cfg.budget_updates // 2, cfg.budget_updates) == pytest.approx(0.6, abs=1e-4)
    # 主設定：常數學習率
    assert learning_rate_at(GANConfig(), 12345) == 2e-4
