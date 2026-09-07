# 基準 U-Net：基準 DDPM 與軸向 A、B、C 都用它。
"""類別條件的 U-Net，預測 ε（軸向 B 則預測速度 v）。

U-Net 的形狀之所以適合這個任務：去雜訊同時需要「這一小塊的紋理該長什麼樣」
（局部、高解析度）與「這整張圖是哪個數字」（全域、低解析度）。編碼器逐步降低
解析度換取語意，解碼器再升回來，而 skip 連接把編碼器每一層的高解析度細節直接
送到對應的解碼層——沒有 skip 的話，細節在瓶頸處就被壓掉了，輸出會糊。

同一個類別必須同時能跑 28×28 的像素空間與 7×7 的潛空間（軸向 C），
所以上採樣是對齊到 skip 的尺寸，而不是固定放大兩倍。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from genlab.config import UNetConfig
from genlab.nn.blocks import AttentionBlock, Downsample, ResidualBlock, Upsample
from genlab.nn.embeddings import ConditioningEmbedding


class UNet(nn.Module):
    """§4.4 的 U-Net。

    結構：初始卷積；三個解析度層，每層下行兩個 residual block、上行兩個；
    第二層（索引 1）與瓶頸有注意力；串接式 skip。

    上下行各兩個 block 的記帳是平衡的：下行每層推兩個 skip，上行每層消耗兩個，
    共 6 對 6，初始卷積的輸出不當 skip。
    """

    def __init__(self, config: UNetConfig | None = None) -> None:
        super().__init__()
        cfg = config if config is not None else UNetConfig()
        self.config = cfg

        cond_dim = cfg.time_embed_dim
        self.conditioning = ConditioningEmbedding(cond_dim, cfg.num_classes)

        channels = [cfg.base_channels * m for m in cfg.channel_mults]
        num_levels = len(channels)
        groups = cfg.num_groups

        self.input_conv = nn.Conv2d(cfg.in_channels, channels[0], kernel_size=3, padding=1)

        # --- 下行 ---
        self.down_blocks = nn.ModuleList()
        self.down_attn = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        current = channels[0]
        for level, ch in enumerate(channels):
            blocks = nn.ModuleList()
            attns = nn.ModuleList()
            for _ in range(cfg.num_res_blocks):
                blocks.append(ResidualBlock(current, ch, cond_dim, groups))
                current = ch
                attns.append(
                    AttentionBlock(ch, cfg.num_heads, groups)
                    if level in cfg.attention_levels
                    else nn.Identity()
                )
            self.down_blocks.append(blocks)
            self.down_attn.append(attns)
            # 最後一層之後不再下採樣：瓶頸就在該層的解析度上。
            self.downsamplers.append(Downsample(ch) if level < num_levels - 1 else nn.Identity())

        # --- 瓶頸 ---
        self.mid_block1 = ResidualBlock(current, current, cond_dim, groups)
        self.mid_attn = (
            AttentionBlock(current, cfg.num_heads, groups) if cfg.attention_in_bottleneck else nn.Identity()
        )
        self.mid_block2 = ResidualBlock(current, current, cond_dim, groups)

        # --- 上行 ---
        # 每個上行 block 會串接一個 skip，所以輸入通道是「目前通道 + 該 skip 的通道」。
        skip_channels: list[int] = []
        c = channels[0]
        for level, ch in enumerate(channels):
            for _ in range(cfg.num_res_blocks):
                c = ch
                skip_channels.append(c)

        self.up_blocks = nn.ModuleList()
        self.up_attn = nn.ModuleList()
        self.upsamplers = nn.ModuleList()
        for level in reversed(range(num_levels)):
            ch = channels[level]
            blocks = nn.ModuleList()
            attns = nn.ModuleList()
            for _ in range(cfg.num_res_blocks):
                skip_ch = skip_channels.pop()
                blocks.append(ResidualBlock(current + skip_ch, ch, cond_dim, groups))
                current = ch
                attns.append(
                    AttentionBlock(ch, cfg.num_heads, groups)
                    if level in cfg.attention_levels
                    else nn.Identity()
                )
            self.up_blocks.append(blocks)
            self.up_attn.append(attns)
            self.upsamplers.append(Upsample(ch) if level > 0 else nn.Identity())

        # --- 輸出 ---
        from genlab.nn.blocks import normalization

        self.out_norm = normalization(current, groups)
        self.out_conv = nn.Conv2d(current, cfg.out_channels, kernel_size=3, padding=1)
        # 輸出層零初始化：訓練一開始網路預測的 ε 恆為零，損失就是 ‖ε‖²，
        # 梯度乾淨且不會被隨機的大幅輸出帶偏。
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: Tensor, timesteps: Tensor, labels: Tensor) -> Tensor:
        cond = self.conditioning(timesteps, labels)

        h = self.input_conv(x)
        skips: list[Tensor] = []

        for level, (blocks, attns) in enumerate(zip(self.down_blocks, self.down_attn)):
            for block, attn in zip(blocks, attns):
                h = attn(block(h, cond))
                skips.append(h)
            h = self.downsamplers[level](h)

        h = self.mid_block2(self.mid_attn(self.mid_block1(h, cond)), cond)

        for blocks, attns, upsampler in zip(self.up_blocks, self.up_attn, self.upsamplers):
            for block, attn in zip(blocks, attns):
                h = attn(block(torch.cat([h, skips.pop()], dim=1), cond))
            if not isinstance(upsampler, nn.Identity):
                # 對齊到「下一個要串接的 skip」的空間大小。固定放大兩倍在 7→4→2
                # 這條路徑上回不去（4 的兩倍是 8，不是 7）。
                target = skips[-1].shape[-2:]
                h = upsampler(h, (int(target[0]), int(target[1])))

        assert not skips, "skip 沒有被消耗完；上下行的 block 數不對稱"
        return self.out_conv(torch.nn.functional.silu(self.out_norm(h)))

    @property
    def null_label_index(self) -> int:
        """classifier-free guidance 用的 null token 索引。

        取樣器只透過這個屬性認識模型的條件介面（`diffusion/cfg.py`），
        所以 DiT 與潛空間包裝也必須提供同名屬性。
        """
        return self.conditioning.label.null_index

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


__all__ = ["UNet"]
