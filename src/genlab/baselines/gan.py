# 設定 F 與 F0 的損失、正則與排程（plan.md §4.4、§4.5）：hinge／非飽和／minimax、R1、正交正則、F0 的學習率與動量。
"""GAN 的「怎麼打分」。網路在 `nn/gan.py`，迴圈在 `training_gan.py`。

- hinge（Miyato et al. 2018 Eq. 16–17；Miyato & Koyama 2018 Eq. 11）：
  L_D = E[max(0, 1 − D(x, y))] + E[max(0, 1 + D(G(z), y))]，L_G = −E[D(G(z), y)]。
- 非飽和（Goodfellow et al. 2014 §3 的建議）：L_D 是兩邊的 BCE-with-logits，L_G = −E[log σ(D(G(z)))] = softplus(−D)。
- minimax（原始的飽和形式，只換 G）：L_G = E[log(1 − σ(D(G(z))))] = −softplus(D)。
- R1（Mescheder et al. 2018 Eq. 9）：(γ/2)·E_real[‖∇_x D(x)‖²]，每一步 D 都算，不做 lazy。
- 正交正則（Brock et al. 2019 Eq. 3 的去對角線版）：β Σ_W ‖W Wᵀ ⊙ (1 − I)‖²_F，只作用在 G 的 Linear／Conv／ConvT。
- F0 的排程（Mirza & Osindero 2014 §4.1）：lr_t = max(0.1 · 1.00004^(−t), 1e-6)，動量由 0.5 線性走到 0.7。
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genlab.config import GANConfig

DLoss = Callable[[Tensor, Tensor], Tensor]
GLoss = Callable[[Tensor], Tensor]


# --------------------------------------------------------------------------------------
# 損失
# --------------------------------------------------------------------------------------


def hinge_d_loss(d_real: Tensor, d_fake: Tensor) -> Tensor:
    return F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean()


def hinge_g_loss(d_fake: Tensor) -> Tensor:
    return -d_fake.mean()


def ns_d_loss(d_real: Tensor, d_fake: Tensor) -> Tensor:
    """−log σ(D(x)) − log(1 − σ(D(G(z))))，寫成 softplus 才不會在 σ 飽和時失去精度。"""
    return F.softplus(-d_real).mean() + F.softplus(d_fake).mean()


def ns_g_loss(d_fake: Tensor) -> Tensor:
    """非飽和：最大化 log σ(D(G(z)))。"""
    return F.softplus(-d_fake).mean()


def minimax_g_loss(d_fake: Tensor) -> Tensor:
    """原始的 minimax：最小化 log(1 − σ(D(G(z))))；D 很有把握時梯度消失（Goodfellow et al. 2014 §3）。"""
    return -F.softplus(d_fake).mean()


def make_losses(loss: str) -> tuple[DLoss, GLoss]:
    """`loss` ∈ {hinge, ns, minimax} → (判別器損失, 生成器損失)。minimax 只換 G 的那一半。"""
    if loss == "hinge":
        return hinge_d_loss, hinge_g_loss
    if loss == "ns":
        return ns_d_loss, ns_g_loss
    if loss == "minimax":
        return ns_d_loss, minimax_g_loss
    raise ValueError(f"未知的 GAN 損失 {loss!r}；可用的是 hinge、ns、minimax")


# --------------------------------------------------------------------------------------
# 正則
# --------------------------------------------------------------------------------------


def r1_penalty(d_real: Tensor, real: Tensor, gamma: float) -> Tensor:
    """(γ/2)·E[‖∇_x D(x)‖²]，`real` 必須 `requires_grad`，`d_real = D(real)` 由它算出。"""
    (grad,) = torch.autograd.grad(d_real.sum(), real, create_graph=True)
    return 0.5 * gamma * grad.flatten(1).pow(2).sum(dim=1).mean()


def orthogonal_regularisation(model: nn.Module, beta: float) -> Tensor:
    """β Σ ‖W Wᵀ ⊙ (1 − I)‖²_F，W 攤成 (out, −1)；正交（列兩兩正交）的矩陣為 0。"""
    total: Tensor | None = None
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
            w = m.weight.reshape(m.weight.shape[0], -1)
            gram = w @ w.t()
            off = gram - torch.diag(torch.diagonal(gram))
            term = off.pow(2).sum()
            total = term if total is None else total + term
    if total is None:
        raise ValueError("模型裡沒有 Linear／Conv 權重可以正則")
    return beta * total


# --------------------------------------------------------------------------------------
# F0 的排程
# --------------------------------------------------------------------------------------


def learning_rate_at(config: GANConfig, step: int) -> float:
    """第 `step` 次 G 更新（由 0 起算）用的學習率：max(lr · lr_decay^(−step), lr_min)。`lr_decay = 1` 就是常數。"""
    return max(config.lr * config.lr_decay ** (-step), config.lr_min)


def momentum_at(config: GANConfig, step: int, total_steps: int) -> float:
    """動量由 `momentum_start` 線性走到 `momentum_end`：第 0 步是起點，第 total − 1 步是終點。"""
    if total_steps <= 1:
        return config.momentum_end
    fraction = min(max(step / (total_steps - 1), 0.0), 1.0)
    return config.momentum_start + (config.momentum_end - config.momentum_start) * fraction


# --------------------------------------------------------------------------------------
# 探針 FD 的收斂統計量（§5 Phase 8 的 G-F(iii)）
# --------------------------------------------------------------------------------------

FD_STABILITY_WINDOW = 10
FD_DRIFT_BASE_THRESHOLD = 0.10
FD_DRIFT_NULL_FACTOR = 1.5
PROBE_NULL_REPETITIONS = 200


def fd_stability_statistics(fd_curve, null: dict | None = None) -> dict | None:  # noqa: ANN001
    """最後 `FD_STABILITY_WINDOW` 個 epoch 的探針 FD：判定用漂移量 B，原統計量 A 只作資訊欄。

    B = |mean(後半) − mean(前半)| / mean(視窗)，門檻 max(0.10, 1.5 × q95_B)，q95_B 是同一個統計量在探針
    null 分布（`results/reference/probe_null.json`，參考集固定、獨立抽的真實子集當假 epoch 序列）下的
    第 95 百分位；沒有 null 時用 0.10 並標明。A = (max − min)/mean 與它的 q95 一起記，不判定。
    2026-09-14 改定的理由：探針 FD 收斂後落在自己的有限樣本地板上，A 量到的是抽樣抖動，模型越好、
    FD 越貼地板、相對抖動越大，原門檻等於懲罰好模型；收斂的意思是沒有趨勢，B 量的正是趨勢。
    """
    if not fd_curve or len(fd_curve) < FD_STABILITY_WINDOW:
        return None
    window = [float(v) for v in fd_curve[-FD_STABILITY_WINDOW:]]
    mean = sum(window) / len(window)
    half = len(window) // 2
    if mean <= 0:
        drift, ratio = float("inf"), float("inf")
    else:
        drift = abs(sum(window[half:]) / (len(window) - half) - sum(window[:half]) / half) / mean
        ratio = (max(window) - min(window)) / mean
    stat_b = (null or {}).get("statistic_b") or {}
    stat_a = (null or {}).get("statistic_a") or {}
    q95_b = stat_b.get("q95")
    threshold = max(FD_DRIFT_BASE_THRESHOLD, FD_DRIFT_NULL_FACTOR * q95_b) if q95_b is not None else FD_DRIFT_BASE_THRESHOLD
    return {
        "window": FD_STABILITY_WINDOW,
        "min": min(window),
        "max": max(window),
        "mean": mean,
        "drift_b": drift,
        "threshold_b": threshold,
        "base_threshold_b": FD_DRIFT_BASE_THRESHOLD,
        "null_factor": FD_DRIFT_NULL_FACTOR,
        "null_available": q95_b is not None,
        "null_median_b": stat_b.get("median"),
        "null_q95_b": q95_b,
        "ratio_a": ratio,
        "null_median_a": stat_a.get("median"),
        "null_q95_a": stat_a.get("q95"),
        "decides": "drift_b",
        "informational": ["ratio_a"],
        "passed": bool(drift <= threshold),
    }


__all__ = [
    "DLoss",
    "FD_DRIFT_BASE_THRESHOLD",
    "FD_DRIFT_NULL_FACTOR",
    "FD_STABILITY_WINDOW",
    "GLoss",
    "PROBE_NULL_REPETITIONS",
    "fd_stability_statistics",
    "hinge_d_loss",
    "hinge_g_loss",
    "learning_rate_at",
    "make_losses",
    "minimax_g_loss",
    "momentum_at",
    "ns_d_loss",
    "ns_g_loss",
    "orthogonal_regularisation",
    "r1_penalty",
]
