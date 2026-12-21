# DiT：把 U-Net 換成 Transformer 骨幹（plan.md §4.4，軸向 D）。
"""同一個目標、同一個取樣器、同一個操作空間，只換掉「用什麼網路做預測」。

U-Net 的歸納偏置是**局部性**：卷積核只看鄰近的像素，長距離的關係要靠堆疊層數與
下採樣慢慢累積。Transformer 反過來——把影像切成 patch 當作 token，第一層的自注意力
就讓每個 patch 看見所有其他 patch，位置資訊則由固定的位置嵌入補回來。
軸向 D 問的就是：在同樣的參數預算下，這個交換划不划算。

**adaLN-Zero 是這個架構的關鍵。** 條件向量 c = t_emb + y_emb 不是加到 token 上，
而是**生成每一層 LayerNorm 的 scale 與 shift**，外加一個 gate 乘在殘差分支上：

    x ← x + gate_attn · attn(modulate(norm(x), shift_attn, scale_attn))
    x ← x + gate_mlp  · mlp (modulate(norm(x), shift_mlp,  scale_mlp))

gate 的投影零初始化，所以**初始化時每個 block 都是恆等映射、整個網路輸出恰好是 0**。
這件事很實際：一個 depth 很大的 Transformer 如果一開始就對輸入做一堆隨機變換，
訓練初期的梯度會非常吵；從恆等映射出發，網路是「逐步打開」每一層的。
§5 Phase 5 任務 1 把「初始化輸出恰好為 0」列為測試，因為零初始化只要漏掉一處
（例如只做了 gate、忘了最後一層）就會安靜地失效——網路照樣訓練，只是初期不穩。

LayerNorm 不帶 affine 參數（`elementwise_affine=False`）：scale 與 shift 由 adaLN 提供，
再留一組可學的 affine 等於同一件事有兩個來源，兩者會互相抵銷得莫名其妙。

網路只輸出一個與輸入同形狀的預測（ε 或速度，依訓練目標）、沒有學習變異數的頭（§4.4），
所以損失與同目標的 U-Net 設定**逐字相同**——這正是「只換骨幹」的意思。
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from genlab.config import DiTConfig
from genlab.nn.embeddings import ClassEmbedding, TimestepEmbedding, sincos_2d_embedding


def patchify(x: Tensor, patch_size: int) -> Tensor:
    """(B, C, H, W) -> (B, L, C·p·p)，**列優先**。

    順序必須與 `sincos_2d_embedding` 一致：token 0 是左上角、往右走完一列再換下一列。
    兩邊不一致不會報錯，只會讓每個 patch 拿到別人的位置嵌入，而網路仍然學得起來
    （它會去適應那個錯誤的映射），只是圖上的空間關係全被打亂。
    """
    b, c, h, w = x.shape
    p = patch_size
    if h % p != 0 or w % p != 0:
        raise ValueError(f"影像尺寸 {h}×{w} 無法被 patch {p} 整除")
    grid_h, grid_w = h // p, w // p
    # (B, C, gh, p, gw, p) -> (B, gh, gw, C, p, p) -> (B, L, C·p·p)
    x = x.reshape(b, c, grid_h, p, grid_w, p)
    x = x.permute(0, 2, 4, 1, 3, 5)
    return x.reshape(b, grid_h * grid_w, c * p * p)


def unpatchify(tokens: Tensor, patch_size: int, grid_h: int, grid_w: int, channels: int) -> Tensor:
    """`patchify` 的逆運算：(B, L, C·p·p) -> (B, C, H, W)。"""
    b, length, _ = tokens.shape
    if length != grid_h * grid_w:
        raise ValueError(f"token 數 {length} 與網格 {grid_h}×{grid_w} 不符")
    p = patch_size
    x = tokens.reshape(b, grid_h, grid_w, channels, p, p)
    x = x.permute(0, 3, 1, 4, 2, 5)
    return x.reshape(b, channels, grid_h * p, grid_w * p)


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    """adaLN 的調變：`x · (1 + scale) + shift`，scale 與 shift 是逐樣本的。

    寫成 `1 + scale` 而不是 `scale`，是為了讓「scale 的投影輸出 0」對應到恆等映射。
    零初始化才有意義。
    """
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class Attention(nn.Module):
    """作用在 token 序列上的顯式多頭自注意力。

    與 `blocks.AttentionBlock` 刻意分開：那一個吃 (B, C, H, W)、自帶 GroupNorm 與
    殘差相加，這一個吃 (B, L, D)、正規化與殘差都由外面的 adaLN-Zero 負責。
    介面與職責都不同，硬要共用會讓兩邊都多出用不到的分支。

    這裡同樣不呼叫 `F.scaled_dot_product_attention`（§2.1），
    所以 (B, heads, L, L) 的分數矩陣是實體張量；像素 DiT 在 MNIST 的 L = 196 時每個頭是 196²（CIFAR-10 的 L 是 256），
    潛空間 DiT 的 L 是潛碼的 patch 數，小得多。
    """

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"寬度 {dim} 無法被 {num_heads} 個頭整除")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        b, length, dim = x.shape
        qkv = self.qkv(x).reshape(b, length, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # 3 個 (B, heads, L, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        out = torch.matmul(torch.softmax(scores, dim=-1), v)
        out = out.transpose(1, 2).reshape(b, length, dim)
        return self.proj(out)


class DiTBlock(nn.Module):
    """一個 DiT block：adaLN-Zero 調變的注意力分支加 MLP 分支。

    `Linear(d → 6d)` 一次生出六個向量：兩個分支各要 shift、scale、gate。
    一次投影而不是六次，是因為它們都是同一個 c 的線性函數，合併只是把六個矩陣
    並排放，參數量相同但少五次 kernel 啟動。
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim)
        )
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        # 零初始化：六個輸出全為 0，於是 scale = 0（調變成恆等）、gate = 0
        # （兩個殘差分支都被關掉），整個 block 在初始化時是恆等映射。
        nn.init.zeros_(self.modulation[1].weight)
        nn.init.zeros_(self.modulation[1].bias)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.modulation(c).chunk(6, dim=1)
        x = x + gate_a.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_a, scale_a))
        x = x + gate_m.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_m, scale_m))
        return x


class FinalLayer(nn.Module):
    """最後一層：adaLN 調變後線性映到 p·p·C。

    這一層也零初始化。只把 block 的 gate 歸零、卻讓最後一層帶隨機權重的話，
    網路的初始輸出是「零向量經過一個隨機線性層」——仍然是 0，
    但一旦某個 block 開始作用，最後一層的隨機性就直接進入輸出。
    兩處一起歸零，「初始化即恆等」才是整條路徑的性質。
    """

    def __init__(self, dim: int, patch_size: int, out_channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(dim, patch_size * patch_size * out_channels)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        for module in (self.linear, self.modulation[1]):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        shift, scale = self.modulation(c).chunk(2, dim=1)
        return self.linear(modulate(self.norm(x), shift, scale))


class DiT(nn.Module):
    """軸向 D 的骨幹。介面與 `UNet` 相同：`forward(x, t, y)` 回傳與 x 同形狀的預測。

    `null_label_index` 是取樣器對模型的唯一額外要求（`diffusion/cfg.py` 的 Protocol），
    所以 guidance、取樣器、訓練迴圈全部不必知道這裡換了骨幹。
    """

    def __init__(self, config: DiTConfig) -> None:
        super().__init__()
        self.config = config
        p = config.patch_size
        if config.image_size % p != 0:
            raise ValueError(f"影像尺寸 {config.image_size} 無法被 patch {p} 整除")
        self.grid = config.image_size // p
        self.num_patches = self.grid * self.grid
        self.null_label_index = config.num_classes

        self.patch_embed = nn.Linear(config.in_channels * p * p, config.hidden_size)
        # 位置嵌入是固定的（§4.4），所以進 buffer 而不是 parameter：
        # 它會跟著 state_dict 存讀、跟著 .to(device) 搬，但不進 optimizer、
        # 也不算進「參數量」——而參數量正是軸向 D 要與 U-Net 配平的那個量。
        self.register_buffer(
            "pos_embed",
            sincos_2d_embedding(self.grid, self.grid, config.hidden_size).unsqueeze(0),
            persistent=False,
        )
        # §4.4：正弦嵌入固定 256 維，再由 MLP 映到 d。d 為了配參數量可能不是 256。
        self.time = TimestepEmbedding(config.hidden_size, sin_dim=config.time_embed_dim)
        self.label = ClassEmbedding(config.num_classes, config.hidden_size)
        self.blocks = nn.ModuleList(
            DiTBlock(config.hidden_size, config.num_heads, config.mlp_ratio)
            for _ in range(config.depth)
        )
        self.final = FinalLayer(config.hidden_size, p, config.in_channels)

    def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
        tokens = self.patch_embed(patchify(x, self.config.patch_size)) + self.pos_embed
        c = self.time(t) + self.label(y)
        for block in self.blocks:
            tokens = block(tokens, c)
        return unpatchify(
            self.final(tokens, c),
            self.config.patch_size,
            self.grid,
            self.grid,
            self.config.in_channels,
        )


def naive_attention_reference(attention: Attention, x: Tensor) -> Tensor:
    """逐頭迴圈的樸素注意力，只用於測試。

    向量化的版本把 reshape、permute 與 batched matmul 疊在一起，任何一步的維度
    對調寫錯都不會報錯——形狀仍然對得上，只是每個頭看到的是別人的 key。
    一份笨但明顯正確的實作是唯一能釘住這件事的參照。
    """
    b, length, dim = x.shape
    head_dim = attention.head_dim
    qkv = attention.qkv(x)
    outputs = []
    for head in range(attention.num_heads):
        start = head * head_dim
        q = qkv[:, :, start : start + head_dim]
        k = qkv[:, :, dim + start : dim + start + head_dim]
        v = qkv[:, :, 2 * dim + start : 2 * dim + start + head_dim]
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(head_dim)
        outputs.append(torch.matmul(torch.softmax(scores, dim=-1), v))
    return attention.proj(torch.cat(outputs, dim=-1))


__all__ = [
    "Attention",
    "DiT",
    "DiTBlock",
    "FinalLayer",
    "modulate",
    "naive_attention_reference",
    "patchify",
    "unpatchify",
]
