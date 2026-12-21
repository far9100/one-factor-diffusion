# 事後密度估計（Ghosh et al. 2020）：逐類的全共變異高斯與對角 GMM，供 gauss／gmm 取樣器（plan.md §4.6）。
"""VAE 與自編碼器從 N(0, I) 取樣經解碼器得到的影像不像資料，原因之一是聚合後驗不是 N(0, I)
（Dai & Wipf 2019）。事後密度估計不改模型，只把先驗換成「在訓練影像的後驗均值上擬合出來的
分布」：每個類別一個全共變異高斯（`gauss`）或一個 K 分量的對角 GMM（`gmm`）。

擬合在生成時就地進行（§4.6）：MNIST 是 60,000 個後驗均值、20 或 196 維（CIFAR-10 是 50,000 個，E 的 20 維或自編碼器的 256、768 維）、K = 10，EM 100 步在 GPU 上
是幾秒的事，不值得多一個快取檔與一條「快取是不是過期」的判斷。種子是
`fit_seed(model, train_seed)`（§4.8），寫進 cell JSON 的 `metadata.seeds.fit`。

EM 自寫（§2.1 不允許 sklearn／`torch.distributions`）。全程 float64：對數似然是幾千個
幾百維高斯密度的 log-sum-exp，float32 的累積誤差會讓「單調不減」這條性質在測試裡失效。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import torch
from torch import Tensor

from genlab.data import Split


@torch.no_grad()
def posterior_means(
    encode: Callable[[Tensor, Tensor], Tensor], split: Split, *, batch_size: int = 512
) -> Tensor:
    """對整個 split 算後驗均值 μ_φ(x, y)，回傳 (N, *潛碼形狀) 的 float32 張量。

    `encode(images, labels)` 回傳均值（不取樣）：Ghosh et al. 是在均值上擬合；
    在後驗樣本上擬合會把後驗的變異數也算進密度，抽出來的潛碼比訓練時解碼器看過的更散。
    """
    chunks = []
    for start in range(0, len(split), batch_size):
        images = split.images[start : start + batch_size]
        labels = split.labels[start : start + batch_size]
        chunks.append(encode(images, labels).detach())
    return torch.cat(chunks)


# --------------------------------------------------------------------------------------
# 逐類全共變異高斯（`gauss`）
# --------------------------------------------------------------------------------------


@dataclass
class ClassGaussian:
    """每類一個 N(μ_c, Σ_c)，以 Cholesky 因子儲存。`shape` 是單個潛碼的形狀。"""

    means: Tensor  # (C, D) float64
    chol: Tensor  # (C, D, D) float64，Σ_c = L_c L_cᵀ
    shape: tuple[int, ...]
    ridge: float

    def sample(self, labels: Tensor, *, generator: torch.Generator) -> Tensor:
        # 亂數在 generator 的裝置上抽（torch 要求 generator 與張量同裝置），參數跟著搬過去。
        n = labels.shape[0]
        device = generator.device
        means = self.means.to(device)
        chol = self.chol.to(device)
        labels = labels.to(device)
        eps = torch.randn((n, means.shape[1]), generator=generator, device=device, dtype=torch.float64)
        z = means[labels] + torch.einsum("nij,nj->ni", chol[labels], eps)
        return z.to(torch.float32).reshape(n, *self.shape)


def fit_class_gaussian(
    features: Tensor, labels: Tensor, *, num_classes: int = 10, ridge: float = 1e-6
) -> ClassGaussian:
    """對每個類別擬合全共變異高斯：樣本均值、無偏共變異加 ridge · I，再 Cholesky。

    ridge 防的是奇異：C-link 的潛碼在 MNIST 是 196 維、每類約 6,000 點（CIFAR-10 主資料集 768 維、每類 5,000 點），
    共變異通常滿秩，但 β_kl = 1e-4
    的自編碼器可能有幾個幾乎沒用到的維度，其變異數接近 0。Cholesky 失敗直接讓例外浮上來，
    不做退化的替代：一個擬合不出來的密度不該安靜地變成別的東西。
    """
    if features.shape[0] != labels.shape[0]:
        raise ValueError("特徵與標籤數量不符")
    shape = tuple(features.shape[1:])
    flat = features.reshape(features.shape[0], -1).to(torch.float64)
    dim = flat.shape[1]
    eye = torch.eye(dim, dtype=torch.float64, device=flat.device)
    means = []
    chols = []
    for c in range(num_classes):
        x = flat[labels == c]
        if x.shape[0] <= dim:
            raise ValueError(f"類別 {c} 只有 {x.shape[0]} 個點，估不出 {dim} 維的全共變異")
        mean = x.mean(dim=0)
        centred = x - mean
        cov = centred.T @ centred / (x.shape[0] - 1) + ridge * eye
        means.append(mean)
        chols.append(torch.linalg.cholesky(cov))
    return ClassGaussian(torch.stack(means), torch.stack(chols), shape, ridge)


# --------------------------------------------------------------------------------------
# 對角 GMM 的 EM（`gmm`）
# --------------------------------------------------------------------------------------


@dataclass
class ClassGMM:
    """每類一個 K 分量的對角 GMM。`log_likelihoods[c]` 是該類 EM 每一步的平均對數似然。"""

    weights: Tensor  # (C, K) float64
    means: Tensor  # (C, K, D) float64
    variances: Tensor  # (C, K, D) float64
    shape: tuple[int, ...]
    log_likelihoods: list[list[float]] = field(default_factory=list)

    @property
    def components(self) -> int:
        return int(self.weights.shape[1])

    def sample(self, labels: Tensor, *, generator: torch.Generator) -> Tensor:
        n = labels.shape[0]
        device = generator.device
        labels = labels.to(device)
        weights = self.weights.to(device)
        means = self.means.to(device)
        variances = self.variances.to(device)
        # 先抽分量再抽高斯：兩次都從同一個 generator，順序固定，結果才可重現。
        comps = torch.multinomial(weights[labels].to(torch.float32), 1, generator=generator).squeeze(1)
        mu = means[labels, comps]
        var = variances[labels, comps]
        eps = torch.randn(mu.shape, generator=generator, device=device, dtype=torch.float64)
        z = mu + var.sqrt() * eps
        return z.to(torch.float32).reshape(n, *self.shape)


def _log_gaussian_diag(x: Tensor, means: Tensor, variances: Tensor) -> Tensor:
    """log N(x_n | μ_k, diag σ_k²) 對每個 (n, k)。x (n, D)，means／variances (K, D)。"""
    log_norm = -0.5 * (variances.log() + math.log(2.0 * math.pi)).sum(dim=1)  # (K,)
    diff = x.unsqueeze(1) - means.unsqueeze(0)  # (n, K, D)
    quad = (diff.square() / variances.unsqueeze(0)).sum(dim=2)  # (n, K)
    return log_norm.unsqueeze(0) - 0.5 * quad


def _kmeans_plus_plus(x: Tensor, k: int, generator: torch.Generator) -> Tensor:
    """k-means++ 的初始中心：第一個隨機、之後依「到已選中心的最小距離平方」加權抽。"""
    n = x.shape[0]
    first = int(torch.randint(n, (1,), generator=generator, device=generator.device))
    centres = [x[first]]
    for _ in range(1, k):
        stacked = torch.stack(centres)
        d2 = torch.cdist(x, stacked).square().min(dim=1).values
        # multinomial 要求機率張量與 generator 同裝置。
        probs = (d2 / d2.sum()).to(torch.float32).to(generator.device)
        index = int(torch.multinomial(probs, 1, generator=generator))
        centres.append(x[index])
    return torch.stack(centres)


def fit_gmm(
    x: Tensor,
    k: int,
    *,
    steps: int,
    variance_floor: float,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor, Tensor, list[float]]:
    """對 (n, D) 的點擬合 K 分量對角 GMM，固定跑 `steps` 步 EM。

    回傳 (weights (K,), means (K, D), variances (K, D), 每步的平均對數似然)。
    初始化：k-means++ 選中心、變異數用全體每維的變異數、權重均勻。
    M 步把變異數夾在 `variance_floor` 以上：一個分量若坍到單一點上，變異數會趨近 0、
    對數似然趨近無限大，那不是更好的擬合而是退化。空分量（責任總和幾乎為 0）以目前
    混合最解釋不了的那個點重新播種，權重 1/n，變異數回到全體的變異數。
    """
    x = x.to(torch.float64)
    n, dim = x.shape
    if n <= k:
        raise ValueError(f"只有 {n} 個點，擬合不了 {k} 個分量")
    global_var = x.var(dim=0, unbiased=False).clamp_min(variance_floor)
    means = _kmeans_plus_plus(x, k, generator).clone()
    variances = global_var.unsqueeze(0).repeat(k, 1)
    weights = torch.full((k,), 1.0 / k, dtype=torch.float64, device=x.device)
    history: list[float] = []

    for _ in range(steps):
        # E 步
        log_joint = weights.log().unsqueeze(0) + _log_gaussian_diag(x, means, variances)  # (n, K)
        log_evidence = torch.logsumexp(log_joint, dim=1)  # (n,)
        history.append(float(log_evidence.mean()))
        resp = (log_joint - log_evidence.unsqueeze(1)).exp()  # (n, K)
        # M 步
        counts = resp.sum(dim=0)  # (K,)
        empty = counts < 1e-8
        safe_counts = counts.clamp_min(1e-8)
        new_means = (resp.T @ x) / safe_counts.unsqueeze(1)
        diff = x.unsqueeze(1) - new_means.unsqueeze(0)
        new_var = (resp.unsqueeze(2) * diff.square()).sum(dim=0) / safe_counts.unsqueeze(1)
        new_var = new_var.clamp_min(variance_floor)
        new_weights = counts / n
        if bool(empty.any()):
            worst = int(log_evidence.argmin())
            for j in torch.nonzero(empty).flatten().tolist():
                new_means[j] = x[worst]
                new_var[j] = global_var
                new_weights[j] = 1.0 / n
            new_weights = new_weights / new_weights.sum()
        means, variances, weights = new_means, new_var, new_weights

    return weights, means, variances, history


def fit_class_gmm(
    features: Tensor,
    labels: Tensor,
    *,
    components: int,
    steps: int,
    variance_floor: float,
    generator: torch.Generator,
    num_classes: int = 10,
) -> ClassGMM:
    """對每個類別各擬合一個 GMM。`generator` 只用在初始化（k-means++ 的抽樣）。"""
    if features.shape[0] != labels.shape[0]:
        raise ValueError("特徵與標籤數量不符")
    shape = tuple(features.shape[1:])
    flat = features.reshape(features.shape[0], -1).to(torch.float64)
    weights, means, variances, histories = [], [], [], []
    for c in range(num_classes):
        w, m, v, hist = fit_gmm(
            flat[labels == c], components, steps=steps, variance_floor=variance_floor, generator=generator
        )
        weights.append(w)
        means.append(m)
        variances.append(v)
        histories.append(hist)
    return ClassGMM(torch.stack(weights), torch.stack(means), torch.stack(variances), shape, histories)


__all__ = [
    "ClassGMM",
    "ClassGaussian",
    "fit_class_gaussian",
    "fit_class_gmm",
    "fit_gmm",
    "posterior_means",
]
