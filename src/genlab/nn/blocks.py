# U-Net 的組成元件：殘差區塊、顯式自注意力、下採樣與上採樣。
"""這些元件全部自己寫（plan.md §2.1）。

特別是注意力：`nn.MultiheadAttention` 與 `F.scaled_dot_product_attention` 都不使用，
q/k/v 的矩陣乘法與 softmax 都寫出來。代價是速度與記憶體（分數矩陣要顯式生成），
好處是每一步都看得見，而且可以用「逐頭迴圈」這個樸素實作來當測試的對照組。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def normalization(channels: int, num_groups: int) -> nn.GroupNorm:
    """GroupNorm。

    不用 BatchNorm：擴散訓練的每個 batch 內混雜著各種時間步，批次統計量因此
    在不同 batch 之間劇烈跳動；而且取樣時 batch 大小與訓練時不同，
    BatchNorm 的訓練／推論行為差異會直接汙染樣本。GroupNorm 只在單一樣本內
    做正規化，沒有這些問題。
    """
    if channels % num_groups != 0:
        # 通道數少於群數時退化成 LayerNorm 式的單群，比直接報錯有用。
        num_groups = math.gcd(channels, num_groups) or 1
    return nn.GroupNorm(num_groups=num_groups, num_channels=channels)


class ResidualBlock(nn.Module):
    """兩層卷積的殘差區塊，中間注入條件向量。

    條件向量（時間 + 類別）先經一個線性層投影成本區塊的通道數，再以偏置的形式
    加到第一層卷積的輸出上。這是 DDPM 的作法：讓每一層都能依據「現在是第幾步、
    要畫哪個類別」調整自己的行為，而不是只在輸入端告訴網路一次。

    輸入與輸出通道數不同時，殘差路徑上放一個 1×1 卷積對齊維度。
    """

    def __init__(self, in_channels: int, out_channels: int, cond_dim: int, num_groups: int = 8) -> None:
        super().__init__()
        self.norm1 = normalization(in_channels, num_groups)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.cond_proj = nn.Linear(cond_dim, out_channels)
        self.norm2 = normalization(out_channels, num_groups)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.cond_proj(F.silu(cond))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """顯式的多頭自注意力，作用在空間位置上。

    把 (B, C, H, W) 攤成 H·W 個 token，每個 token 是一個 C 維向量，然後讓所有位置
    互相看見。卷積的感受野是局部的，堆疊很多層才能讓兩端的像素互相影響；
    注意力一步就做到，所以放在解析度較低的層（此處是第二層與瓶頸）性價比最高——
    分數矩陣是 (H·W)²，在全解析度上會很貴，在第二層與瓶頸上就便宜得多（MNIST 是 28×28 對 14×14 與 7×7）。

    這裡刻意不呼叫 `F.scaled_dot_product_attention`（§2.1），
    所以 (B·heads, N, N) 的分數矩陣是實體張量。生成時的批次大小要據此挑選。
    """

    def __init__(self, channels: int, num_heads: int = 4, num_groups: int = 8) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"通道數 {channels} 無法被 {num_heads} 個頭整除")
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.norm = normalization(channels, num_groups)
        self.to_qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        # 輸出投影零初始化，使區塊在初始化時是恆等映射。注意力剛開始是隨機的，
        # 讓它一開始不干擾主幹，訓練初期會穩定得多。
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        n = h * w
        qkv = self.to_qkv(self.norm(x))
        # (B, 3C, H, W) -> 3 個 (B, heads, N, head_dim)
        qkv = qkv.reshape(b, 3, self.num_heads, self.head_dim, n).permute(1, 0, 2, 4, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)  # (B, heads, N, head_dim)

        out = out.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    """步幅 2 的卷積下採樣。

    用帶步幅的卷積而非池化：池化是固定的平均或取最大，卷積讓網路自己學要保留什麼。
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.op = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.op(x)


class Upsample(nn.Module):
    """最近鄰上採樣接一個卷積，且尺寸對齊到指定的目標。

    為什麼是「對齊到目標尺寸」而不是「固定放大兩倍」：同一個 U-Net 類別要同時吃
    像素空間與潛空間（MNIST 是 28×28 與 7×7，CIFAR-10 是 32×32 與 8×8）。28 → 14 → 7 放大兩倍剛好回得去，
    但 7 → 4 → 2 不行（4 的兩倍是 8，不是 7）。插值到「即將串接的那個 skip
    的空間大小」，任何邊長都自動正確。

    先插值再卷積、而不是用轉置卷積，是為了避免棋盤格狀的偽影。
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: Tensor, size: tuple[int, int]) -> Tensor:
        return self.conv(F.interpolate(x, size=size, mode="nearest"))


def naive_attention_reference(block: AttentionBlock, x: Tensor) -> Tensor:
    """`AttentionBlock` 的樸素對照實作：逐頭迴圈，供測試比對。

    向量化的實作把 reshape、permute 與 transpose 疊在一起，最容易出錯的正是
    「頭」與「空間位置」這兩個軸被弄反——那種錯誤不會讓形狀不對，只會讓結果安靜地錯。
    這裡用最笨但最難寫錯的方式再算一次，兩者必須逐元素相符。
    """
    b, c, h, w = x.shape
    n = h * w
    qkv = block.to_qkv(block.norm(x))
    q_all, k_all, v_all = qkv.chunk(3, dim=1)

    outputs = []
    for head in range(block.num_heads):
        lo = head * block.head_dim
        hi = lo + block.head_dim
        q = q_all[:, lo:hi].reshape(b, block.head_dim, n).transpose(1, 2)  # (B, N, d)
        k = k_all[:, lo:hi].reshape(b, block.head_dim, n).transpose(1, 2)
        v = v_all[:, lo:hi].reshape(b, block.head_dim, n).transpose(1, 2)
        scores = (q @ k.transpose(1, 2)) / math.sqrt(block.head_dim)
        out = torch.softmax(scores, dim=-1) @ v  # (B, N, d)
        outputs.append(out.transpose(1, 2))  # (B, d, N)

    merged = torch.cat(outputs, dim=1).reshape(b, c, h, w)
    return x + block.proj(merged)


__all__ = [
    "AttentionBlock",
    "Downsample",
    "ResidualBlock",
    "Upsample",
    "naive_attention_reference",
    "normalization",
]
