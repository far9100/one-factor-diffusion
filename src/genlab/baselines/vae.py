# 設定 E 的似然與估計量（plan.md §4.4、§4.7、§4.8）：Bernoulli／continuous Bernoulli／高斯、資料表示法、ELBO、IWAE、保險絲。
"""VAE 的「怎麼打分」都在這裡；網路在 `nn/vae.py`。

**主設定：Bernoulli 配動態二值化**（Kingma et al. 2014 M2；Burda et al. 2016）。每批用 Bernoulli(x) 重抽一次
二值影像，編碼器看到的也是二值影像（映回 [-1, 1]），與文獻的 MNIST VAE 一致；log p ≤ 0，ELBO 有界。
解碼器均值的最佳解 λ = E[x_b | z] 就是灰階強度本身，所以生成影像仍在灰階域。
這是 MNIST 的主設定；Bernoulli 配二值化對彩色影像沒有意義，CIFAR-10 的 E 用下面的高斯似然（plan.md §1.2）。

**高斯似然**（Rybkin et al. 2021；E-lik 的變體 `cvae_bern_pixel_sigma`，也是 CIFAR-10 三個執行目錄裡的 E）。
解碼器的均值是 σ(ℓ)，標準差是一個全域可學的純量；資料是 [0, 1] 的強度本身，不做二值化（`gaussian_log_prob`）。

**Continuous Bernoulli**（Loaiza-Ganem & Cunningham 2019；E-lik 的消融）。對 [0, 1] 的灰階像素，
Bernoulli 的 x log λ + (1 − x) log(1 − λ) 漏了正規化常數 C(λ) = 2 atanh(1 − 2λ) / (1 − 2λ)（λ = 1/2 時為 2）。
以 logits 參數化，λ = σ(ℓ)，1 − 2λ = −tanh(ℓ/2)，atanh(1 − 2λ) = −ℓ/2，所以 C(σ(ℓ)) = ℓ / tanh(ℓ/2)：
在 |ℓ| < 0.1 這個 0/0 附近用級數 2·(1 + u²/3 − u⁴/45 + 2u⁶/945)，u = ℓ/2，截斷誤差在 u⁸ 的量級（< 1e-16）。
兩個分支都用 `torch.where` 的「雙重 where」寫法，未被選中的分支在任何 ℓ 上都有限，梯度才不會帶進 NaN。
**它在有原子的資料上沒有上界**：x = 0 且 λ → 0 時 log p(0 | λ) = log C(λ) + log(1 − λ) ≈ log|ℓ| → ∞
（Loaiza-Ganem & Cunningham 2019 Prop. 3 之後的討論；Theis et al. 2016 §3.1）。MNIST 有八成像素恰為 0，
實測中 CB 配灰階的訓練因此把 logits 推到約 2 × 10⁴、ELBO 到正六千 nats，聚合後驗偏離先驗（CHANGELOG 2026-09-14-10、-12），
這也是主設定改用 Bernoulli 配二值化的原因。
消融裡的兩個對策：去量化 (x_int + u) / 256（Theis et al. 2016 §3.1）與 CB 論文 §5.2 的扭曲 f_γ(x) = γ + (1 − 2γ)x。

**ELBO 與 IWAE**（Kingma & Welling 2014；Burda et al. 2016）。ELBO 用解析 KL；
IWAE-k 是 log (1/k) Σ_k p(x | z_k, y) p(z_k) / q(z_k | x, y)，z_k ~ q。
兩者都逐張影像以 nats 計；類別邊際化 log p(x) = log Σ_y (1/10) p(x | y) 在外層對十個類別跑
（§4.8 的 `vae_likelihood`）。Jensen 不等式保證同一批權重上的 IWAE 不小於它們的平均
（單樣本 ELBO 的蒙地卡羅估計），`likelihood_report` 拿這個當執行期的一致性斷言。

**保險絲**（§4.5）：對連續似然（CB、高斯），測試集後驗均值重建的每像素對數似然 > 5 nats 或 |logits| 的
99 百分位 > 200 就標 `degenerate_likelihood`，只標不擋——消融要看得到它飛掉。
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genlab.config import VAEConfig
from genlab.nn.autoencoder import kl_divergence

# |ℓ| 小於這個值用級數算 log C（見模組說明）。
LOG_C_SERIES_BOUND = 0.1
LOG_2PI = math.log(2.0 * math.pi)


# --------------------------------------------------------------------------------------
# 資料的值域
# --------------------------------------------------------------------------------------


def to_unit(images: Tensor) -> Tensor:
    """儲存的 [-1, 1] 影像 → 似然用的 [0, 1]。"""
    return ((images + 1.0) * 0.5).clamp(0.0, 1.0)


def dynamic_binarise(x_unit: Tensor, generator: torch.Generator | None) -> Tensor:
    """Bernoulli(x) 的一次抽樣：每個像素以機率 x 為 1。"""
    u = torch.rand(x_unit.shape, generator=generator, device=x_unit.device, dtype=x_unit.dtype)
    return (u < x_unit).to(x_unit.dtype)


def dequantise(x_unit: Tensor, generator: torch.Generator | None) -> Tensor:
    """Theis et al. 2016 §3.1：整數像素 x_int ∈ {0, …, 255} 加 U[0, 1) 再除以 256，落在 [0, 1)，原子消失。"""
    integers = (x_unit * 255.0).round()
    u = torch.rand(x_unit.shape, generator=generator, device=x_unit.device, dtype=x_unit.dtype)
    return (integers + u) / 256.0


def warp(x_unit: Tensor, gamma: float) -> Tensor:
    """Loaiza-Ganem & Cunningham 2019 §5.2 的 f_γ(x) = γ + (1 − 2γ)x，γ ∈ [0, 0.5)：把 [0, 1] 壓進 [γ, 1 − γ]。"""
    return gamma + (1.0 - 2.0 * gamma) * x_unit


def unwarp(value: Tensor, gamma: float) -> Tensor:
    """f_γ⁻¹，夾回 [0, 1]（生成影像映回原始的域）。"""
    return ((value - gamma) / (1.0 - 2.0 * gamma)).clamp(0.0, 1.0)


def prepare_inputs(
    images: Tensor, config: VAEConfig, generator: torch.Generator | None
) -> tuple[Tensor, Tensor]:
    """回 (編碼器輸入, 似然的目標)，依 `config.data`。

    `grey`：編碼器看原始的 [-1, 1] 影像，目標是它映到 [0, 1] 的版本。
    `binarise`／`dequantise`／`warp`：先把 [0, 1] 的影像變換成目標，編碼器看 2·目標 − 1——
    模型從頭到尾只看同一種表示法，測試集的似然才與訓練的一致（二值化的才能與文獻對照）。
    """
    x = to_unit(images)
    if config.data == "binarise":
        target = dynamic_binarise(x, generator)
    elif config.data == "dequantise":
        target = dequantise(x, generator)
    elif config.data == "warp":
        target = warp(x, config.warp_gamma)
    elif config.data == "grey":
        return images, x
    else:
        raise ValueError(f"未知的資料表示法 {config.data!r}")
    return target * 2.0 - 1.0, target


# --------------------------------------------------------------------------------------
# continuous Bernoulli
# --------------------------------------------------------------------------------------


def log_c_from_logits(logits: Tensor) -> Tensor:
    """log C(σ(ℓ)) = log(ℓ / tanh(ℓ/2))；|ℓ| < 0.1 用級數。"""
    small = logits.abs() < LOG_C_SERIES_BOUND
    safe = torch.where(small, torch.ones_like(logits), logits)
    closed = torch.log(safe / torch.tanh(safe * 0.5))
    u2 = (logits * 0.5).pow(2)
    series = math.log(2.0) + torch.log1p(u2 / 3.0 - u2.pow(2) / 45.0 + 2.0 * u2.pow(3) / 945.0)
    return torch.where(small, series, closed)


def log_c_from_lambda(lam: Tensor) -> Tensor:
    """封閉式 log C(λ) = log(2 atanh(1 − 2λ) / (1 − 2λ))，只給測試對照用；λ = 1/2 會是 0/0。"""
    t = 1.0 - 2.0 * lam
    return torch.log(2.0 * torch.atanh(t) / t)


CB_MEAN_SERIES_BOUND = 0.1


def continuous_bernoulli_mean(logits: Tensor) -> Tensor:
    """CB(σ(ℓ)) 的均值 μ(λ) = λ/(2λ − 1) + 1/(2 tanh⁻¹(1 − 2λ))（Loaiza-Ganem & Cunningham 2019 Eq. 8）。

    CB 的均值不是 λ：論文 Prop. 5 說最大似然讓 μ(λ) 等於資料，所以解碼器對強度的預測是 μ(λ)。
    以 logits 寫就是 [0, 1] 上截斷指數分布的均值 μ(ℓ) = 1/(1 − e^{−ℓ}) − 1/ℓ，且 μ(−ℓ) = 1 − μ(ℓ)；
    |ℓ| < 0.1 時兩項各自發散、相減失去精度，改用級數 1/2 + ℓ/12 − ℓ³/720（誤差 O(ℓ⁵)）。
    雙重 `where` 讓小 |ℓ| 的分支不會在另一支算出 inf。
    """
    small = logits.abs() < CB_MEAN_SERIES_BOUND
    safe = torch.where(small, torch.ones_like(logits), logits.abs())
    positive = -1.0 / torch.expm1(-safe) - 1.0 / safe
    closed = torch.where(logits >= 0, positive, 1.0 - positive)
    series = 0.5 + logits / 12.0 - logits.pow(3) / 720.0
    return torch.where(small, series, closed)


def continuous_bernoulli_log_prob(x: Tensor, logits: Tensor) -> Tensor:
    """log CB(x | σ(ℓ)) 逐張影像在像素上加總。x ∈ [0, 1]。

    x log λ + (1 − x) log(1 − λ) 就是 −BCE-with-logits，在 logits 上算才穩定；再加 log C。
    """
    per_pixel = -F.binary_cross_entropy_with_logits(logits, x, reduction="none") + log_c_from_logits(logits)
    return per_pixel.flatten(1).sum(dim=1)


def bernoulli_log_prob(x: Tensor, logits: Tensor) -> Tensor:
    """log Bern(x | σ(ℓ)) 逐張影像加總（x 為二值時是密度，灰階時只是文獻裡那個不歸一的分數）。"""
    return (-F.binary_cross_entropy_with_logits(logits, x, reduction="none")).flatten(1).sum(dim=1)


def gaussian_log_prob(x: Tensor, logits: Tensor, log_sigma: Tensor) -> Tensor:
    """log N(x | σ(ℓ), σ²) 逐張影像加總；σ 是一個全域可學的純量（Rybkin et al. 2021）。"""
    mean = torch.sigmoid(logits)
    per_pixel = -0.5 * ((x - mean) / log_sigma.exp()).pow(2) - log_sigma - 0.5 * LOG_2PI
    return per_pixel.flatten(1).sum(dim=1)


def reconstruction_log_prob(
    target: Tensor, logits: Tensor, likelihood: str, log_sigma: Tensor | None = None
) -> Tensor:
    if likelihood == "cb":
        return continuous_bernoulli_log_prob(target, logits)
    if likelihood == "bernoulli":
        return bernoulli_log_prob(target, logits)
    if likelihood == "gaussian":
        if log_sigma is None:
            raise ValueError("高斯似然需要 log_sigma")
        return gaussian_log_prob(target, logits, log_sigma)
    raise ValueError(f"未知似然 {likelihood!r}")


# --------------------------------------------------------------------------------------
# 高斯的 KL 與對數密度
# --------------------------------------------------------------------------------------


def gaussian_kl(mu: Tensor, logvar: Tensor) -> Tensor:
    """KL(N(μ, σ²) ‖ N(0, I))，逐張影像在潛碼維度上加總（與自編碼器同一個封閉式）。"""
    return kl_divergence(mu, logvar)


def gaussian_log_density(z: Tensor, mu: Tensor, logvar: Tensor) -> Tensor:
    """log N(z | μ, diag σ²) 在維度上加總；IWAE 的 log q(z | x, y)。"""
    return (-0.5 * ((z - mu).pow(2) / logvar.exp() + logvar + LOG_2PI)).flatten(1).sum(dim=1)


def standard_normal_log_density(z: Tensor) -> Tensor:
    """log N(z | 0, I)；IWAE 的 log p(z)。"""
    return (-0.5 * (z.pow(2) + LOG_2PI)).flatten(1).sum(dim=1)


# --------------------------------------------------------------------------------------
# ELBO（訓練損失）
# --------------------------------------------------------------------------------------


def elbo_terms(
    model: nn.Module, encoder_input: Tensor, target: Tensor, labels: Tensor, generator: torch.Generator | None
) -> tuple[Tensor, Tensor]:
    """一個後驗樣本（L = 1）的 (log p(x | z, y), KL)，都是 (B,)。"""
    mu, logvar = model.encode(encoder_input, labels)
    z = model.reparameterise(mu, logvar, generator)
    logits = model.decode_logits(z, labels)
    log_px = reconstruction_log_prob(target, logits, model.config.likelihood, model.log_sigma)
    return log_px, gaussian_kl(mu, logvar)


def negative_elbo_loss_fn(config: VAEConfig) -> Callable[[nn.Module, Tensor, Tensor, torch.Generator], Tensor]:
    """`training.train()` 用的損失：每張影像的 −log p(x | z, y) + β·KL，對批次取平均（§4.5）。

    重參數化的雜訊與（Bernoulli 變體的）二值化都用訓練迴圈給的 generator，
    所以整條軌跡由訓練種子決定。β ≠ 1 只影響訓練目標；評估用的 ELBO 永遠是 β = 1 的真下界。
    """

    def loss_fn(net: nn.Module, images: Tensor, labels: Tensor, generator: torch.Generator) -> Tensor:
        encoder_input, target = prepare_inputs(images, config, generator)
        log_px, kl = elbo_terms(net, encoder_input, target, labels, generator)
        return (-log_px + config.beta * kl).mean()

    return loss_fn


# --------------------------------------------------------------------------------------
# IWAE 與測試集似然
# --------------------------------------------------------------------------------------


def iwae_from_log_weights(log_w: Tensor) -> Tensor:
    """(B, k) 的對數重要性權重 → IWAE-k 的 log p(x) 估計 (B,)：logsumexp 減 log k。"""
    return torch.logsumexp(log_w, dim=1) - math.log(log_w.shape[1])


@torch.no_grad()
def importance_log_weights(
    model: nn.Module,
    encoder_input: Tensor,
    target: Tensor,
    labels: Tensor,
    k: int,
    *,
    generator: torch.Generator,
    chunk_samples: int = 100,
) -> tuple[Tensor, Tensor, Tensor]:
    """回 (log w, log p(x | z, y), KL)：前兩個是 (B, k)，第三個是 (B,) 的解析 KL。

    k 個樣本分成每塊 `chunk_samples` 個：一塊要跑 B × chunk_samples 次解碼器，
    50 張 × 100 個樣本是 5,000 次、約 0.75 GB 的啟動值（§4.8）。
    """
    mu, logvar = model.encode(encoder_input, labels)
    batch = mu.shape[0]
    std = (0.5 * logvar).exp()
    log_w_chunks: list[Tensor] = []
    log_px_chunks: list[Tensor] = []
    for start in range(0, k, chunk_samples):
        m = min(chunk_samples, k - start)
        eps = torch.randn((m, *mu.shape), generator=generator, device=mu.device, dtype=mu.dtype)
        z = (mu[None] + std[None] * eps).reshape(m * batch, -1)
        # (m, B) 攤平後是「樣本優先」的順序，標籤與目標各重複 m 次就對得上。
        flat_labels = labels.repeat(m)
        logits = model.decode_logits(z, flat_labels)
        log_px = reconstruction_log_prob(
            target.repeat(m, *([1] * (target.ndim - 1))), logits, model.config.likelihood, model.log_sigma
        )
        log_ratio = standard_normal_log_density(z) - gaussian_log_density(z, mu.repeat(m, 1), logvar.repeat(m, 1))
        log_w_chunks.append((log_px + log_ratio).view(m, batch).t())
        log_px_chunks.append(log_px.view(m, batch).t())
    return torch.cat(log_w_chunks, dim=1), torch.cat(log_px_chunks, dim=1), gaussian_kl(mu, logvar)


def iwae_log_marginal(
    model: nn.Module, encoder_input: Tensor, target: Tensor, labels: Tensor, k: int,
    *, generator: torch.Generator, chunk_samples: int = 100,
) -> Tensor:
    """IWAE-k 的 log p(x | y) 估計，(B,)。"""
    log_w, _, _ = importance_log_weights(
        model, encoder_input, target, labels, k, generator=generator, chunk_samples=chunk_samples
    )
    return iwae_from_log_weights(log_w)


def class_marginal(per_class: Tensor) -> Tensor:
    """(N, C) 的 log p(x | y = c) → log p(x) = log Σ_c (1/C) p(x | c)，(N,)。"""
    return torch.logsumexp(per_class, dim=1) - math.log(per_class.shape[1])


@torch.no_grad()
def per_class_bounds(
    model: nn.Module,
    encoder_input: Tensor,
    target: Tensor,
    *,
    k: int,
    generator: torch.Generator,
    chunk_images: int = 50,
    chunk_samples: int = 100,
    num_classes: int = 10,
) -> dict[str, Tensor]:
    """對每張影像與每個類別 c 算三個量，各是 (N, C)：

    - `iwae`：IWAE-k 的 log p(x | c)；
    - `elbo`：解析 KL 的 ELBO，E_q[log p(x | z, c)] 以同一批 k 個樣本平均；
    - `elbo_mc`：同一批對數權重的平均（單樣本 ELBO 的蒙地卡羅估計），恆 ≤ `iwae`。

    類別迴圈在最外層、影像分塊在內層（§4.8）：同一個類別的一塊影像共用一次編碼。
    """
    n = encoder_input.shape[0]
    device = encoder_input.device
    keys = ("iwae", "elbo", "elbo_mc", "reconstruction", "kl")
    out = {key: torch.empty(n, num_classes, dtype=torch.float64, device=device) for key in keys}
    for c in range(num_classes):
        for start in range(0, n, chunk_images):
            stop = min(start + chunk_images, n)
            labels = torch.full((stop - start,), c, dtype=torch.int64, device=device)
            log_w, log_px, kl = importance_log_weights(
                model, encoder_input[start:stop], target[start:stop], labels, k,
                generator=generator, chunk_samples=chunk_samples,
            )
            recon = log_px.mean(dim=1).double()
            out["iwae"][start:stop, c] = iwae_from_log_weights(log_w).double()
            out["reconstruction"][start:stop, c] = recon
            out["kl"][start:stop, c] = kl.double()
            out["elbo"][start:stop, c] = recon - kl.double()
            out["elbo_mc"][start:stop, c] = log_w.mean(dim=1).double()
    return out


@torch.no_grad()
def likelihood_report(
    model: nn.Module,
    images: Tensor,
    labels: Tensor,
    *,
    k: int,
    generator: torch.Generator,
    chunk_images: int = 50,
    chunk_samples: int = 100,
    binarise_generator: torch.Generator | None = None,
) -> dict:
    """測試集的似然摘要（§4.8 的 `vae_likelihood`），全部是每張影像的平均 nats。

    給的是 [-1, 1] 的影像與真實標籤；資料表示法（二值化、去量化）用 `binarise_generator` 對整個集合
    變換**一次**（不是每個類別各抽一次，否則十個類別看到的不是同一張影像）。
    `*_true_label` 以真實標籤為條件；`*_class_marginal` 對十個類別邊際化；
    `reconstruction_true_label` 與 `kl_true_label` 是 ELBO 的兩個分項（§4.8）。
    執行期斷言：每個 (影像, 類別) 上 IWAE ≥ 同一批權重的平均——這是 Jensen 不等式，
    不成立只可能是估計量寫錯。
    """
    encoder_input, target = prepare_inputs(images, model.config, binarise_generator)

    bounds = per_class_bounds(
        model, encoder_input, target, k=k, generator=generator,
        chunk_images=chunk_images, chunk_samples=chunk_samples,
    )
    if not bool((bounds["iwae"] >= bounds["elbo_mc"] - 1e-6).all()):
        raise AssertionError("IWAE 小於同一批權重的平均；估計量與 Jensen 不等式矛盾")

    index = labels.view(-1, 1)
    true_label = {key: value.gather(1, index).squeeze(1) for key, value in bounds.items()}
    marginal = {key: class_marginal(bounds[key]) for key in ("iwae", "elbo", "elbo_mc")}
    report = {
        "n_images": int(images.shape[0]),
        "k": int(k),
        "elbo_samples": int(k),
        "binarised": model.config.data == "binarise",
        "data": model.config.data,
        "likelihood": model.config.likelihood,
        "elbo_true_label": float(true_label["elbo"].mean()),
        "reconstruction_true_label": float(true_label["reconstruction"].mean()),
        "kl_true_label": float(true_label["kl"].mean()),
        "elbo_mc_true_label": float(true_label["elbo_mc"].mean()),
        "iwae_true_label": float(true_label["iwae"].mean()),
        "elbo_class_marginal": float(marginal["elbo"].mean()),
        "elbo_mc_class_marginal": float(marginal["elbo_mc"].mean()),
        "iwae_class_marginal": float(marginal["iwae"].mean()),
    }
    report["nll_class_marginal"] = -report["iwae_class_marginal"]
    report["nll_true_label"] = -report["iwae_true_label"]
    return report


@torch.no_grad()
def aggregate_posterior_kl(
    model: nn.Module,
    images: Tensor,
    labels: Tensor,
    *,
    generator: torch.Generator | None,
    batch_size: int = 512,
    num_classes: int = 10,
) -> dict:
    """聚合後驗對 N(0, I) 的 KL（§4.8）：每類以一個對角高斯近似 q_agg(z | y) = (1/N_y) Σ_x q(z | x, y)。

    對角高斯的均值是 μ_x 的平均，變異數是 E[σ_x²] + Var[μ_x]（全變異公式），
    KL(N(m, diag v) ‖ N(0, I)) = ½ Σ_j (m_j² + v_j − 1 − log v_j)。它回答的是「先驗取樣為什麼壞、
    事後密度取樣為什麼好」：這個數字大，N(0, I) 抽到的 z 就落在編碼器不會產生的地方。
    另給把十類合併的 `pooled`。
    """
    cfg = model.config
    d = cfg.d_z
    device = images.device
    sum_mu = torch.zeros(num_classes, d, dtype=torch.float64, device=device)
    sum_mu2 = torch.zeros_like(sum_mu)
    sum_var = torch.zeros_like(sum_mu)
    counts = torch.zeros(num_classes, dtype=torch.float64, device=device)
    for start in range(0, images.shape[0], batch_size):
        chunk_labels = labels[start : start + batch_size]
        encoder_input, _ = prepare_inputs(images[start : start + batch_size], cfg, generator)
        mu, logvar = model.encode(encoder_input, chunk_labels)
        mu, var = mu.double(), logvar.double().exp()
        sum_mu.index_add_(0, chunk_labels, mu)
        sum_mu2.index_add_(0, chunk_labels, mu.pow(2))
        sum_var.index_add_(0, chunk_labels, var)
        counts.index_add_(0, chunk_labels, torch.ones_like(chunk_labels, dtype=torch.float64))

    def kl_of(s_mu: Tensor, s_mu2: Tensor, s_var: Tensor, n: Tensor) -> float:
        m = s_mu / n
        v = (s_var / n + s_mu2 / n - m.pow(2)).clamp_min(1e-12)
        return float(0.5 * (m.pow(2) + v - 1.0 - v.log()).sum())

    per_class = [kl_of(sum_mu[c], sum_mu2[c], sum_var[c], counts[c]) for c in range(num_classes)]
    pooled = kl_of(sum_mu.sum(0), sum_mu2.sum(0), sum_var.sum(0), counts.sum())
    return {
        "per_class": per_class,
        "mean": sum(per_class) / num_classes,
        "pooled": pooled,
        "n": int(counts.sum()),
        "d_z": int(d),
        "approximation": "diagonal Gaussian per class, mean of mu and E[sigma^2] + Var[mu]",
    }


# --------------------------------------------------------------------------------------
# 保險絲（§4.5）：連續似然飛掉的偵測，只標不擋
# --------------------------------------------------------------------------------------

FUSE_PER_PIXEL_NATS = 5.0
FUSE_LOGIT_P99 = 200.0
CONTINUOUS_LIKELIHOODS = ("cb", "gaussian")


def logit_percentile(logits: Tensor, q: float = 0.99) -> float:
    """|logits| 的第 q 分位（預設 99 百分位），用 kthvalue 算，不受 `torch.quantile` 的大小限制。"""
    flat = logits.detach().abs().flatten().float()
    k = min(flat.numel(), max(1, int(math.ceil(q * flat.numel()))))
    return float(flat.kthvalue(k).values)


def degenerate_likelihood_flag(likelihood: str, per_pixel_log_prob: float, logits_p99: float) -> bool:
    """連續似然（CB、高斯）在有原子的資料上沒有上界；每像素重建對數似然 > 5 nats 或 |ℓ|₉₉ > 200 就是飛了。"""
    if likelihood not in CONTINUOUS_LIKELIHOODS:
        return False
    return bool(per_pixel_log_prob > FUSE_PER_PIXEL_NATS or logits_p99 > FUSE_LOGIT_P99)


# --------------------------------------------------------------------------------------
# 閘門 G-E(ii) 用的統計量
# --------------------------------------------------------------------------------------


@torch.no_grad()
def posterior_mean_variances(model: nn.Module, images: Tensor, labels: Tensor, *, batch_size: int = 512) -> Tensor:
    """Var_x[μ_j(x, y)]，(d_z,)：Burda et al. 2016 §5.2 的 active units 統計量。"""
    means = []
    for start in range(0, images.shape[0], batch_size):
        mu, _ = model.encode(images[start : start + batch_size], labels[start : start + batch_size])
        means.append(mu.double())
    return torch.cat(means).var(dim=0, unbiased=False)


def active_units(variances: Tensor, threshold: float = 0.01) -> int:
    return int((variances > threshold).sum())


__all__ = [
    "CONTINUOUS_LIKELIHOODS",
    "FUSE_LOGIT_P99",
    "FUSE_PER_PIXEL_NATS",
    "LOG_C_SERIES_BOUND",
    "active_units",
    "aggregate_posterior_kl",
    "bernoulli_log_prob",
    "class_marginal",
    "CB_MEAN_SERIES_BOUND",
    "continuous_bernoulli_log_prob",
    "continuous_bernoulli_mean",
    "degenerate_likelihood_flag",
    "dequantise",
    "dynamic_binarise",
    "elbo_terms",
    "gaussian_kl",
    "gaussian_log_density",
    "gaussian_log_prob",
    "importance_log_weights",
    "iwae_from_log_weights",
    "iwae_log_marginal",
    "likelihood_report",
    "log_c_from_lambda",
    "log_c_from_logits",
    "logit_percentile",
    "negative_elbo_loss_fn",
    "per_class_bounds",
    "posterior_mean_variances",
    "prepare_inputs",
    "reconstruction_log_prob",
    "standard_normal_log_density",
    "to_unit",
    "unwarp",
    "warp",
]
