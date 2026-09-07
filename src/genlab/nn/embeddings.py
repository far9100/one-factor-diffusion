# 時間步嵌入與條件向量。所有網路（U-Net 與 DiT）共用同一套。
"""把「現在是第幾步」與「要生成哪個類別」變成網路能用的向量。

擴散網路必須知道自己在雜訊排程的哪個位置：同一張帶雜訊的影像，在 t = 10 與 t = 900
要預測的雜訊量完全不同。但 t 是一個整數，直接餵一個純量進網路，網路很難學到
跨尺度的差異。正弦嵌入把 t 展開成一組不同頻率的正弦與餘弦，使相近的 t 得到相近的
向量、相遠的 t 線性可分——這和 Transformer 的位置編碼是同一個手法，
DDPM 原文也是這樣做的。
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def sinusoidal_embedding(timesteps: Tensor, dim: int, max_period: float = 10_000.0) -> Tensor:
    """正弦時間步嵌入，形狀 (N,) -> (N, dim)。

    接受浮點輸入：DDPM 用 0..T−1 的整數，Flow Matching 則是 t ∈ [0, 1) 乘上 1000
    之後送進來（§4.6），兩者共用同一個嵌入。

    頻率是幾何級數，從 1 到 1/max_period。低頻分量在整個排程上緩慢變化、
    高頻分量能分辨相鄰的步數，兩者合起來讓網路同時看得到粗尺度與細尺度的時間資訊。
    """
    if dim % 2 != 0:
        raise ValueError(f"嵌入維度必須是偶數（正弦與餘弦各半），收到 {dim}")

    half = dim // 2
    # 用 log 空間建立幾何級數，避免在 half 很大時直接連乘造成的數值誤差。
    exponent = -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=timesteps.device) / half
    freqs = torch.exp(exponent)
    args = timesteps.to(torch.float32).unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([torch.cos(args), torch.sin(args)], dim=1)


class TimestepEmbedding(nn.Module):
    """正弦嵌入接一個 MLP。

    只有正弦嵌入是固定的、沒有學習能力；後面接兩層 MLP 讓網路能自己決定要如何
    使用時間資訊。輸出維度就是 §4.4 的 256。
    """

    def __init__(self, dim: int, hidden: int | None = None) -> None:
        super().__init__()
        hidden = hidden if hidden is not None else dim
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, dim))

    def forward(self, timesteps: Tensor) -> Tensor:
        return self.mlp(sinusoidal_embedding(timesteps, self.dim))


class ClassEmbedding(nn.Module):
    """類別嵌入，含 classifier-free guidance 用的 null token。

    嵌入表有 `num_classes + 1` 項：0..9 是真實類別，最後一項是 null。
    訓練時以機率 p_uncond 把標籤換成 null（§4.2），於是同一組權重同時學會了
    條件模型與無條件模型；取樣時把兩者的輸出組合起來就是 guidance。
    不需要另外訓練一個無條件網路，這正是 classifier-free 的意思。
    """

    def __init__(self, num_classes: int, dim: int) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.null_index = num_classes
        self.embedding = nn.Embedding(num_classes + 1, dim)

    def forward(self, labels: Tensor) -> Tensor:
        return self.embedding(labels)

    def null_labels(self, n: int, device: torch.device | str) -> Tensor:
        return torch.full((n,), self.null_index, dtype=torch.int64, device=device)

    def drop_to_null(self, labels: Tensor, p_uncond: float, generator: torch.Generator | None = None) -> Tensor:
        """以機率 p_uncond 逐樣本獨立把標籤換成 null token。

        逐樣本獨立（而非整批一起換）很重要：整批換的話，同一個 batch 內的梯度
        全部來自條件或全部來自無條件，兩種模式的更新就被人為地分開了。
        """
        if p_uncond <= 0.0:
            return labels
        mask = torch.rand(labels.shape, device=labels.device, generator=generator) < p_uncond
        return torch.where(mask, torch.full_like(labels, self.null_index), labels)


class ConditioningEmbedding(nn.Module):
    """時間與類別的和，就是 §4.4 說的「條件向量」。

    相加而非串接：每個 residual block 只要把這一個向量投影成自己的通道數再加到
    hidden state 上即可，不必為每一層準備兩套投影。DDPM 與 DiT 都是這樣做的。
    """

    def __init__(self, dim: int, num_classes: int) -> None:
        super().__init__()
        self.time = TimestepEmbedding(dim)
        self.label = ClassEmbedding(num_classes, dim)
        self.dim = dim

    def forward(self, timesteps: Tensor, labels: Tensor) -> Tensor:
        return self.time(timesteps) + self.label(labels)


__all__ = [
    "ClassEmbedding",
    "ConditioningEmbedding",
    "TimestepEmbedding",
    "sinusoidal_embedding",
]
