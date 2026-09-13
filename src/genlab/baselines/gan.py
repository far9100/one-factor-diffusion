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


__all__ = [
    "DLoss",
    "GLoss",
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
