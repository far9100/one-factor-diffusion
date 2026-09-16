# 設定 E 的類別條件卷積 VAE（plan.md §4.4）：M2 式的標籤條件、輸出 logits 的解碼器。
"""Kingma & Welling 2014 的 VAE，標籤依 Kingma et al. 2014 的 M2 接進來：
p(y) = 1/10、p(z) = N(0, I)、解碼器 p(x | y, z)、編碼器 q(z | x, y)。

網路只負責形狀：編碼器把影像與 10 個 one-hot 常數通道一起卷成 (μ, log σ²)，
解碼器把 [z ⊕ Embedding(y)] 放大回影像大小（MNIST 28×28、Phase 11 的 CIFAR-10 3×32×32）的 **logits** ℓ。似然（Bernoulli、continuous Bernoulli、
高斯）與資料表示法（動態二值化、灰階、去量化、扭曲）全在 `baselines/vae.py`，因為它們是
「怎麼給這些 logits 打分」，不是網路的一部分——主設定與 E-lik 的消融變體共用同一個網路、
只換似然與資料那一對，正是這個分工的用意。

生成影像是解碼器的均值、不抽樣（§4.4）：`decode` 對 Bernoulli 與高斯回 σ(ℓ)，對 continuous Bernoulli 回
μ(λ) = 1/(1 − e^{−ℓ}) − 1/ℓ（Loaiza-Ganem & Cunningham 2019 Eq. 8；λ 本身不是均值，CHANGELOG 2026-09-14-26 之前存的是 λ）。
`decode_logits` 回 ℓ 給似然用——似然在 logits 上算才不會在 λ 貼近 0／1 時失去精度。
扭曲變體的均值活在 f_γ 的值域裡，`decode` 用 f_γ⁻¹ 映回原始的 [0, 1]。

編碼器看的是似然要打分的那個表示法（二值化、去量化、扭曲後的影像映到 [-1, 1]；灰階就是
儲存的影像本身），由 `baselines.vae.prepare_inputs` 決定。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genlab.baselines.vae import continuous_bernoulli_mean
from genlab.config import VAEConfig
from genlab.nn.blocks import normalization

LIKELIHOODS = ("bernoulli", "cb", "gaussian")
DATA_MODES = ("binarise", "grey", "dequantise", "warp")
# 似然與資料表示法必須成對：Bernoulli 只對二值資料是密度，連續似然不能吃二值化的資料。
ALLOWED_PAIRS = {
    "bernoulli": ("binarise",),
    "cb": ("grey", "dequantise", "warp"),
    "gaussian": ("grey", "dequantise", "warp"),
}


def spatial_size(config: VAEConfig) -> int:
    """兩次 stride-2 之後的邊長：28 → 14 → 7、32 → 16 → 8。邊長必須是 4 的倍數，否則解碼器放大不回原尺寸。"""
    if config.image_size % 4 != 0:
        raise ValueError(f"VAE 的 image_size 必須是 4 的倍數，收到 {config.image_size}")
    return config.image_size // 4


def validate_vae_config(config: VAEConfig) -> None:
    if config.likelihood not in LIKELIHOODS:
        raise ValueError(f"未知似然 {config.likelihood!r}；可用的是 {LIKELIHOODS}")
    if config.data not in DATA_MODES:
        raise ValueError(f"未知的資料表示法 {config.data!r}；可用的是 {DATA_MODES}")
    if config.data not in ALLOWED_PAIRS[config.likelihood]:
        raise ValueError(f"似然 {config.likelihood!r} 不能配資料表示法 {config.data!r}（允許 {ALLOWED_PAIRS[config.likelihood]}）")
    if not 0.0 <= config.warp_gamma < 0.5:
        raise ValueError(f"warp_gamma 必須在 [0, 0.5) 內，收到 {config.warp_gamma}")


def one_hot_channels(labels: Tensor, num_classes: int, height: int, width: int, dtype: torch.dtype) -> Tensor:
    """(B,) 的標籤展成 (B, num_classes, H, W) 的常數 one-hot 通道（M2 的條件進編碼器的方式）。"""
    onehot = F.one_hot(labels, num_classes).to(dtype)
    return onehot[:, :, None, None].expand(-1, -1, height, width)


class CVAEEncoder(nn.Module):
    """影像 ⊕ one-hot 通道 → conv 4×4 s2 → conv 4×4 s2 → conv 3×3 → FC → (μ, log σ²)。

    前兩層 stride 2 把邊長壓到四分之一（28 → 7、32 → 8），之後的卷積維持那個邊長；每層卷積後接 GroupNorm 與 SiLU
    （沿用 `nn/blocks.py` 的慣例）。通道數由 `encoder_channels` 給，主設定是 (32, 64, 128)。
    """

    def __init__(self, config: VAEConfig) -> None:
        super().__init__()
        if len(config.encoder_channels) < 2:
            raise ValueError("編碼器至少要兩層 stride-2 卷積才能把邊長壓到四分之一")
        self.config = config
        spatial = spatial_size(config)
        layers: list[nn.Module] = []
        in_ch = config.in_channels + config.num_classes
        for index, out_ch in enumerate(config.encoder_channels):
            if index < 2:
                layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1))
            else:
                layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1))
            layers += [normalization(out_ch, config.num_groups), nn.SiLU()]
            in_ch = out_ch
        self.convs = nn.Sequential(*layers)
        self.fc = nn.Linear(in_ch * spatial * spatial, config.fc_dim)
        # 一個線性層同時吐出 μ 與 log σ²（與自編碼器的 `to_moments` 同一個作法）。
        self.to_moments = nn.Linear(config.fc_dim, 2 * config.d_z)

    def forward(self, x: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
        channels = one_hot_channels(labels, self.config.num_classes, x.shape[-2], x.shape[-1], x.dtype)
        h = self.convs(torch.cat([x, channels], dim=1)).flatten(1)
        h = F.silu(self.fc(h))
        mu, logvar = self.to_moments(h).chunk(2, dim=1)
        return mu, logvar


class CVAEDecoder(nn.Module):
    """[z ⊕ Embedding(10 → 10)(y)] → FC → FC (C·s·s) → convT 4×4 s2 → convT 4×4 s2 → conv 3×3 → logits。

    s 是影像邊長的四分之一（MNIST 7、CIFAR-10 8）。瓶頸的通道數沿用編碼器最後一層（主設定 128），所以 FC 的輸出是 128·s·s；
    兩個轉置卷積各把邊長加倍（7 → 14 → 28、8 → 16 → 32），通道由 `decoder_channels` 給（主設定 (64, 32)），
    最後一層輸出影像的通道數。
    轉置卷積是 §2.1 為 Phase 8 放行的基本層；棋盤格紋路是它的已知缺點，
    但這是 DCGAN／VAE 時代的典型寫法，複刻的就是它。
    """

    def __init__(self, config: VAEConfig) -> None:
        super().__init__()
        spatial = spatial_size(config)
        if spatial * 2 ** len(config.decoder_channels) != config.image_size:
            raise ValueError(
                f"decoder_channels 要恰好兩層才能從 {spatial} 放大到 {config.image_size}，收到 {config.decoder_channels}"
            )
        self.config = config
        self.spatial = spatial
        self.bottleneck = config.encoder_channels[-1]
        self.label_embedding = nn.Embedding(config.num_classes, config.num_classes)
        self.fc1 = nn.Linear(config.d_z + config.num_classes, config.fc_dim)
        self.fc2 = nn.Linear(config.fc_dim, self.bottleneck * spatial * spatial)
        layers: list[nn.Module] = []
        in_ch = self.bottleneck
        for out_ch in config.decoder_channels:
            layers += [
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
                normalization(out_ch, config.num_groups),
                nn.SiLU(),
            ]
            in_ch = out_ch
        self.deconvs = nn.Sequential(*layers)
        self.to_logits = nn.Conv2d(in_ch, config.in_channels, kernel_size=3, padding=1)

    def forward(self, z: Tensor, labels: Tensor) -> Tensor:
        h = torch.cat([z, self.label_embedding(labels)], dim=1)
        h = F.silu(self.fc1(h))
        h = F.silu(self.fc2(h)).view(-1, self.bottleneck, self.spatial, self.spatial)
        return self.to_logits(self.deconvs(h))


class CVAE(nn.Module):
    """編碼器加解碼器，外加重參數化。

    `likelihood == "gaussian"` 時多一個全域可學的 log σ（Rybkin et al. 2021 的 σ-VAE 的
    最簡形式：一個純量）；其他兩種似然沒有這個參數，所以 state_dict 只在那個變體多一個鍵。
    """

    def __init__(self, config: VAEConfig | None = None) -> None:
        super().__init__()
        cfg = config if config is not None else VAEConfig()
        validate_vae_config(cfg)
        self.config = cfg
        self.encoder = CVAEEncoder(cfg)
        self.decoder = CVAEDecoder(cfg)
        self.log_sigma: nn.Parameter | None
        if cfg.likelihood == "gaussian":
            self.log_sigma = nn.Parameter(torch.zeros(()))
        else:
            self.log_sigma = None

    def encode(self, x: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
        return self.encoder(x, labels)

    def decode_logits(self, z: Tensor, labels: Tensor) -> Tensor:
        return self.decoder(z, labels)

    def decode(self, z: Tensor, labels: Tensor) -> Tensor:
        """解碼器均值：生成影像與閘門的重建都用它（§4.4），`to_pixels` 再映到 [-1, 1]。

        Bernoulli 與高斯的均值是 σ(ℓ)；continuous Bernoulli 的均值不是 λ = σ(ℓ) 而是 μ(λ)
        （Loaiza-Ganem & Cunningham 2019 Eq. 8；論文的圖展示的是 λ 本身）。2026-09-14-26 以前 CB 存的是 λ，
        扭曲變體又對 λ 做 f_γ⁻¹，把影像夾成近乎二值。扭曲變體的似然在 f_γ(x) = γ + (1 − 2γ)x 上打分，
        均值也活在那裡，這裡用 f_γ⁻¹ 映回原始的 [0, 1]；不在這裡夾，超出的部分交給 §4.6 唯一的 clamp，
        `clip_fraction` 才看得到。
        """
        logits = self.decoder(z, labels)
        mean = continuous_bernoulli_mean(logits) if self.config.likelihood == "cb" else torch.sigmoid(logits)
        if self.config.data == "warp":
            gamma = self.config.warp_gamma
            mean = (mean - gamma) / (1.0 - 2.0 * gamma)
        return mean

    @staticmethod
    def reparameterise(mu: Tensor, logvar: Tensor, generator: torch.Generator | None = None) -> Tensor:
        """z = μ + σ·ε，ε 由呼叫端的 generator 抽（訓練才由種子決定，§2.3 第 3 條）。"""
        std = (0.5 * logvar).exp()
        noise = torch.randn(mu.shape, generator=generator, device=mu.device, dtype=mu.dtype)
        return mu + std * noise

    def forward(
        self, x: Tensor, labels: Tensor, generator: torch.Generator | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """回 (logits, μ, log σ²)；L = 1 個後驗樣本（§4.5）。"""
        mu, logvar = self.encode(x, labels)
        z = self.reparameterise(mu, logvar, generator)
        return self.decode_logits(z, labels), mu, logvar


__all__ = [
    "ALLOWED_PAIRS",
    "CVAE",
    "CVAEDecoder",
    "CVAEEncoder",
    "DATA_MODES",
    "LIKELIHOODS",
    "one_hot_channels",
    "spatial_size",
    "validate_vae_config",
]
