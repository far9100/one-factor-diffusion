# 事後密度估計的測試：逐類全共變異高斯與對角 GMM 的 EM（plan.md §4.6）。
"""EM 是自寫的，所以要在答案已知的合成資料上釘住：分量的均值與權重要能還原、
對數似然每一步不減、K = 1 要等於閉式的對角高斯 MLE。
"""

from __future__ import annotations

import pytest
import torch

from genlab.baselines.density import (
    fit_class_gaussian,
    fit_class_gmm,
    fit_gmm,
    posterior_means,
)
from genlab.data import Split


def _synthetic_mixture(n_per: int = 1500, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """三個分得開的二維高斯，權重 0.5／0.3／0.2。"""
    g = torch.Generator().manual_seed(seed)
    means = torch.tensor([[0.0, 0.0], [6.0, 0.0], [0.0, 6.0]], dtype=torch.float64)
    stds = torch.tensor([[0.5, 0.8], [0.7, 0.4], [0.6, 0.6]], dtype=torch.float64)
    counts = [int(n_per * 5 / 3), n_per, int(n_per * 2 / 3)]
    pieces = [means[k] + stds[k] * torch.randn(counts[k], 2, generator=g, dtype=torch.float64) for k in range(3)]
    x = torch.cat(pieces)
    weights = torch.tensor(counts, dtype=torch.float64) / sum(counts)
    return x, means, stds, weights


def _match(fitted: torch.Tensor, truth: torch.Tensor) -> list[int]:
    """把擬合的分量對到最近的真實分量（順序不定）。"""
    return [int(torch.cdist(truth[k : k + 1], fitted).argmin()) for k in range(truth.shape[0])]


def test_em_recovers_a_synthetic_mixture() -> None:
    x, means, stds, weights = _synthetic_mixture()
    w, m, v, history = fit_gmm(x, 3, steps=100, variance_floor=1e-4, generator=torch.Generator().manual_seed(1))
    order = _match(m, means)
    assert len(set(order)) == 3, "三個分量各對到一個真實分量"
    assert torch.allclose(m[order], means, atol=0.05)
    assert torch.allclose(w[order], weights, atol=0.02)
    assert torch.allclose(v[order].sqrt(), stds, atol=0.05)
    assert len(history) == 100


def test_em_log_likelihood_is_non_decreasing() -> None:
    x, *_ = _synthetic_mixture()
    _, _, _, history = fit_gmm(x, 3, steps=60, variance_floor=1e-6, generator=torch.Generator().manual_seed(2))
    diffs = [b - a for a, b in zip(history, history[1:])]
    assert min(diffs) >= -1e-9, "EM 的平均對數似然每一步都不該下降"
    assert history[-1] > history[0]


def test_single_component_gmm_equals_the_diagonal_gaussian_mle() -> None:
    x = torch.randn(400, 5, generator=torch.Generator().manual_seed(3), dtype=torch.float64) * 2 + 1
    w, m, v, _ = fit_gmm(x, 1, steps=5, variance_floor=1e-8, generator=torch.Generator().manual_seed(0))
    assert float(w[0]) == pytest.approx(1.0)
    assert torch.allclose(m[0], x.mean(dim=0), atol=1e-9)
    assert torch.allclose(v[0], x.var(dim=0, unbiased=False), atol=1e-9)


def test_em_is_deterministic_for_the_same_seed() -> None:
    x, *_ = _synthetic_mixture(n_per=300)
    a = fit_gmm(x, 3, steps=20, variance_floor=1e-4, generator=torch.Generator().manual_seed(9))
    b = fit_gmm(x, 3, steps=20, variance_floor=1e-4, generator=torch.Generator().manual_seed(9))
    assert torch.equal(a[1], b[1]) and torch.equal(a[0], b[0])


def test_em_rejects_more_components_than_points() -> None:
    with pytest.raises(ValueError):
        fit_gmm(torch.randn(3, 2, dtype=torch.float64), 3, steps=1, variance_floor=1e-4, generator=torch.Generator())


def test_class_gmm_samples_have_the_latent_shape_and_follow_the_labels() -> None:
    g = torch.Generator().manual_seed(0)
    features = torch.randn(600, 4, 7, 7, generator=g)
    labels = torch.arange(10).repeat_interleave(60)
    # 每一類平移到自己的位置，取樣後應該落回那裡
    features = features + labels.view(-1, 1, 1, 1).float() * 3.0
    gmm = fit_class_gmm(features, labels, components=2, steps=20, variance_floor=1e-4, generator=g)
    assert gmm.components == 2 and len(gmm.log_likelihoods) == 10
    query = torch.tensor([0, 9, 9, 4])
    z = gmm.sample(query, generator=torch.Generator().manual_seed(1))
    assert z.shape == (4, 4, 7, 7) and z.dtype == torch.float32
    per_sample_mean = z.flatten(1).mean(dim=1)
    assert torch.allclose(per_sample_mean, query.float() * 3.0, atol=0.6)


def test_class_gaussian_reproduces_mean_and_covariance() -> None:
    g = torch.Generator().manual_seed(5)
    # 一個已知的 3 維高斯：均值 (1, −2, 0.5)，共變異由 A Aᵀ 給
    A = torch.tensor([[1.0, 0.0, 0.0], [0.5, 0.8, 0.0], [-0.3, 0.2, 0.6]], dtype=torch.float64)
    mean = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    x = mean + torch.randn(20_000, 3, generator=g, dtype=torch.float64) @ A.T
    features = x.to(torch.float32).repeat(10, 1)  # 十個類別共用同一批點
    labels = torch.arange(10).repeat_interleave(x.shape[0])

    gauss = fit_class_gaussian(features, labels, ridge=1e-6)
    assert gauss.means.shape == (10, 3) and gauss.chol.shape == (10, 3, 3)
    cov = gauss.chol[0] @ gauss.chol[0].T
    assert torch.allclose(gauss.means[0], x.mean(dim=0), atol=1e-4)
    assert torch.allclose(cov, torch.cov(x.T) + 1e-6 * torch.eye(3, dtype=torch.float64), atol=1e-4)

    z = gauss.sample(torch.zeros(50_000, dtype=torch.int64), generator=torch.Generator().manual_seed(2))
    assert z.shape == (50_000, 3)
    assert torch.allclose(z.mean(dim=0).double(), mean, atol=0.03)
    assert torch.allclose(torch.cov(z.T.double()), A @ A.T, atol=0.05)


def test_class_gaussian_needs_more_points_than_dimensions() -> None:
    features = torch.randn(30, 5)
    labels = torch.arange(10).repeat_interleave(3)  # 每類 3 點、5 維
    with pytest.raises(ValueError):
        fit_class_gaussian(features, labels)


def test_posterior_means_batches_over_the_split(fake_train) -> None:
    seen: list[int] = []

    def encode(images, labels):  # noqa: ANN001
        seen.append(images.shape[0])
        return images.mean(dim=(2, 3)).repeat(1, 4)  # (n, 4)

    split = Split(images=fake_train.images[:70], labels=fake_train.labels[:70])
    mu = posterior_means(encode, split, batch_size=32)
    assert mu.shape == (70, 4)
    assert seen == [32, 32, 6]
