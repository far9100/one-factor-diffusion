# 設定 F 與診斷 F0 的網路（plan.md §4.4）：DCGAN 尺度的條件 G／D、自寫的 spectral norm、條件 BatchNorm、2014 年的 MLP 與 maxout。
"""兩代 GAN 的網路都在這裡；損失、正則與學習率排程在 `baselines/gan.py`，訓練迴圈在 `training_gan.py`。

**設定 F**（Radford et al. 2016 的尺度；Miyato et al. 2018；Miyato & Koyama 2018）：
生成器 z ∈ R¹²⁸ → FC 256·7·7 → CBN → ReLU → convT 4×4 s2 (128) → CBN → ReLU → convT 4×4 s2 (64) → CBN → ReLU
→ conv 3×3 (1) → tanh；判別器 conv 4×4 s2 (64) → LReLU 0.1 → conv 4×4 s2 (128) → LReLU → conv 3×3 (256) → LReLU
→ 全域平均 φ → ψ(φ) + e_yᵀ V φ，每一個權重（含投影表 V）都做 spectral norm；判別器沒有 BatchNorm。
上面是 MNIST 的形狀。生成器的起始邊長是影像邊長的四分之一、輸出通道數等於影像的通道數，判別器的輸入通道同理：
CIFAR-10 是 FC 256·8·8 與 conv 3×3 (3)。

**Spectral norm 自己寫**（§2.1）：W 攤成 (out, −1) 的矩陣，持久的 u、v 以一輪 power iteration 逼近奇異向量，
σ = uᵀ W̃ v，W̄ = W / σ。訓練前向每次更新 u、v，eval 不更新；u、v 視為常數，梯度只穿過 W。

**條件 BatchNorm**：`BatchNorm2d(affine=False)` 接每類的增益 1 + Embedding(y) 與偏置 Embedding(y)，兩張表零初始化，
所以初始時它就是無仿射的 BN。`nn.BatchNorm2d` 在 GAN 生成器內是 §2.1 為 Phase 8 放行的例外——
EMA 生成器的 running statistics 與平均後的權重不配（Brock et al. 2019 App. C.1），由 `training_gan.py`
在寫最終 checkpoint 前重算 standing statistics。

**診斷 F0**（Goodfellow et al. 2014 §5；Mirza & Osindero 2014 §4.1）：z ~ U[−1, 1]¹⁰⁰ → 200 ReLU、y → 1000 ReLU、
合併 → 1200 ReLU → 影像維度（MNIST 784）sigmoid；判別器 x → maxout 240 × 5、y → maxout 50 × 5、合併 → maxout 240 × 4 → 一個 logit；
兩邊的隱藏層後都有 dropout 0.5；判別器看 [0, 1] 的影像。沒有 SN、沒有 BN、PyTorch 的預設初始化。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genlab.config import GANConfig
from genlab.nn.vae import one_hot_channels

SN_EPS = 1e-12


def spatial_size(config: GANConfig) -> int:
    """生成器起始的邊長、判別器兩次 stride-2 之後的邊長：影像邊長的四分之一（28 → 7、32 → 8）。"""
    if config.image_size % 4 != 0:
        raise ValueError(f"GAN 的 image_size 必須是 4 的倍數，收到 {config.image_size}")
    return config.image_size // 4


def image_dim(config: GANConfig) -> int:
    """F0 的 MLP 看的攤平維度：通道 × 邊長²（MNIST 784、CIFAR-10 3,072）。"""
    return config.in_channels * config.image_size * config.image_size


def _l2_normalise(vector: Tensor) -> Tensor:
    return vector / (vector.norm() + SN_EPS)


# --------------------------------------------------------------------------------------
# Spectral normalisation（Miyato et al. 2018 Eq. 8）
# --------------------------------------------------------------------------------------


class _SpectralNormMixin:
    """給 Linear／Conv2d／Embedding 加上 W̄ = W / σ(W) 的混入類別。

    子類別在 `__init__` 的最後呼叫 `reset_sn()`；`normalised_weight()` 在前向裡取代 `self.weight`。
    u（長 out）、v（長 in）是持久的 buffer，跟著 state_dict 走，所以載入 checkpoint 之後
    eval 模式用的是訓練結束時的向量，不是一組新的隨機向量。
    """

    weight: nn.Parameter
    sn_u: Tensor
    sn_v: Tensor

    def _matrix(self) -> Tensor:
        return self.weight.reshape(self.weight.shape[0], -1)

    def reset_sn(self, warmup: int = 1) -> None:
        """（重新）初始化 u、v 並做 `warmup` 輪 power iteration；權重重新初始化之後也要呼叫。"""
        w = self._matrix().detach()
        u = _l2_normalise(torch.randn(w.shape[0], device=w.device, dtype=w.dtype))
        v = _l2_normalise(torch.randn(w.shape[1], device=w.device, dtype=w.dtype))
        if hasattr(self, "sn_u"):
            self.sn_u.copy_(u)
            self.sn_v.copy_(v)
        else:
            self.register_buffer("sn_u", u)  # type: ignore[attr-defined]
            self.register_buffer("sn_v", v)  # type: ignore[attr-defined]
        with torch.no_grad():
            for _ in range(warmup):
                self._power_iteration(w)

    @torch.no_grad()
    def _power_iteration(self, w: Tensor) -> None:
        self.sn_v.copy_(_l2_normalise(w.t() @ self.sn_u))
        self.sn_u.copy_(_l2_normalise(w @ self.sn_v))

    def sigma(self) -> Tensor:
        """目前 u、v 下的 σ 估計（梯度只穿過 W）。

        u、v 先 clone：它們是會被下一次前向就地更新的 buffer，直接放進計算圖的話，
        同一步裡第二次前向（D 先看真實再看生成）會讓第一次的反向找不到原來的版本。
        """
        u, v = self.sn_u.clone(), self.sn_v.clone()
        return torch.dot(u, self._matrix() @ v)

    def normalised_weight(self) -> Tensor:
        if self.training:  # type: ignore[attr-defined]
            self._power_iteration(self._matrix().detach())
        return self.weight / self.sigma()


class SNLinear(nn.Linear, _SpectralNormMixin):
    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.reset_sn()

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.normalised_weight(), self.bias)


class SNConv2d(nn.Conv2d, _SpectralNormMixin):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0) -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.reset_sn()

    def forward(self, x: Tensor) -> Tensor:
        return self._conv_forward(x, self.normalised_weight(), self.bias)


class SNEmbedding(nn.Embedding, _SpectralNormMixin):
    """投影表 V 整張正規化（Miyato & Koyama 2018 對 V 也做 SN）。"""

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__(num_embeddings, embedding_dim)
        self.reset_sn()

    def forward(self, labels: Tensor) -> Tensor:
        return F.embedding(labels, self.normalised_weight())


def _linear(in_features: int, out_features: int, sn: bool) -> nn.Module:
    return SNLinear(in_features, out_features) if sn else nn.Linear(in_features, out_features)


def _conv(in_ch: int, out_ch: int, kernel: int, stride: int, padding: int, sn: bool) -> nn.Module:
    if sn:
        return SNConv2d(in_ch, out_ch, kernel, stride=stride, padding=padding)
    return nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding)


def _embedding(num: int, dim: int, sn: bool) -> nn.Module:
    return SNEmbedding(num, dim) if sn else nn.Embedding(num, dim)


# --------------------------------------------------------------------------------------
# 條件 BatchNorm
# --------------------------------------------------------------------------------------


class ConditionalBatchNorm2d(nn.Module):
    """BN(affine=False) 之後乘 (1 + γ_y)、加 β_y，γ、β 是每類一列的表，零初始化。"""

    def __init__(self, channels: int, num_classes: int) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(channels, affine=False)
        self.gain = nn.Embedding(num_classes, channels)
        self.bias = nn.Embedding(num_classes, channels)
        self.zero_tables()

    def zero_tables(self) -> None:
        nn.init.zeros_(self.gain.weight)
        nn.init.zeros_(self.bias.weight)

    def forward(self, x: Tensor, labels: Tensor) -> Tensor:
        h = self.bn(x)
        gain = 1.0 + self.gain(labels)[:, :, None, None]
        bias = self.bias(labels)[:, :, None, None]
        return h * gain + bias


# --------------------------------------------------------------------------------------
# 初始化
# --------------------------------------------------------------------------------------


def init_weights(module: nn.Module, std: float | None) -> None:
    """DCGAN 的 N(0, std) 初始化（Radford et al. 2016）；`std = None` 保留 PyTorch 的預設（F0）。

    偏置歸零；條件 BN 的兩張表保持零；spectral norm 層在權重改了之後重新暖身 u、v。
    """
    if std is None:
        return
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, std)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)
    for m in module.modules():
        if isinstance(m, ConditionalBatchNorm2d):
            m.zero_tables()
        if isinstance(m, _SpectralNormMixin):
            m.reset_sn()


# --------------------------------------------------------------------------------------
# 設定 F：DCGAN 尺度的條件生成器與投影判別器
# --------------------------------------------------------------------------------------


class Generator(nn.Module):
    """z → FC C₀·s·s → [CBN → ReLU → convT 4×4 s2]… → conv 3×3 → tanh；s 是影像邊長的四分之一。

    `conditioning = "projection"`（主設定）：標籤只經由條件 BN 進來。
    `conditioning = "concat"`（F-cond 消融）：z ⊕ Embedding(10 → 10)(y) 進 FC，BN 改為一般的仿射 BN（Mirza 式）。
    輸出在 (−1, 1)，就是儲存影像的值域（`pixel_transform = identity`）。
    """

    output_range = "signed"

    def __init__(self, config: GANConfig) -> None:
        super().__init__()
        c0, *ups = config.generator_channels
        spatial = spatial_size(config)
        if spatial * 2 ** len(ups) != config.image_size:
            raise ValueError(
                f"generator_channels 要有一個瓶頸加兩個上採樣層才能從 {spatial} 到 {config.image_size}，"
                f"收到 {config.generator_channels}"
            )
        self.config = config
        self.spatial = spatial
        self.projection = config.conditioning == "projection"
        self.bottleneck = c0
        in_dim = config.z_dim + (0 if self.projection else config.num_classes)
        if not self.projection:
            self.label_embedding = nn.Embedding(config.num_classes, config.num_classes)
        self.fc = nn.Linear(in_dim, c0 * spatial * spatial)
        self.norms = nn.ModuleList([self._norm(c0)])
        self.convs = nn.ModuleList()
        in_ch = c0
        for out_ch in ups:
            self.convs.append(nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1))
            self.norms.append(self._norm(out_ch))
            in_ch = out_ch
        self.to_image = nn.Conv2d(in_ch, config.in_channels, kernel_size=3, padding=1)
        init_weights(self, config.init_std)

    def _norm(self, channels: int) -> nn.Module:
        if self.projection:
            return ConditionalBatchNorm2d(channels, self.config.num_classes)
        return nn.BatchNorm2d(channels)

    @staticmethod
    def _apply_norm(norm: nn.Module, h: Tensor, labels: Tensor) -> Tensor:
        return norm(h, labels) if isinstance(norm, ConditionalBatchNorm2d) else norm(h)

    def forward(self, z: Tensor, labels: Tensor) -> Tensor:
        h = z if self.projection else torch.cat([z, self.label_embedding(labels)], dim=1)
        h = self.fc(h).view(-1, self.bottleneck, self.spatial, self.spatial)
        h = F.relu(self._apply_norm(self.norms[0], h, labels))
        for conv, norm in zip(self.convs, self.norms[1:]):
            h = F.relu(self._apply_norm(norm, conv(h), labels))
        return torch.tanh(self.to_image(h))


class ProjectionDiscriminator(nn.Module):
    """conv 4×4 s2 → LReLU → conv 4×4 s2 → LReLU → conv 3×3 → LReLU → 全域平均 φ → ψ(φ) + e_yᵀ V φ。

    `conditioning = "concat"` 時改成輸入接 10 個 one-hot 通道、輸出只有 ψ(φ)。
    `spectral_norm = False`（F-sn 消融）時每一層換成一般的層。回傳 (B,) 的 logit。
    """

    def __init__(self, config: GANConfig) -> None:
        super().__init__()
        self.config = config
        self.projection = config.conditioning == "projection"
        sn = config.spectral_norm
        layers: list[nn.Module] = []
        in_ch = config.in_channels + (0 if self.projection else config.num_classes)
        for index, out_ch in enumerate(config.discriminator_channels):
            if index < 2:
                layers.append(_conv(in_ch, out_ch, 4, 2, 1, sn))
            else:
                layers.append(_conv(in_ch, out_ch, 3, 1, 1, sn))
            layers.append(nn.LeakyReLU(config.leaky_slope))
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        self.feature_dim = in_ch
        self.psi = _linear(in_ch, 1, sn)
        if self.projection:
            self.embed = _embedding(config.num_classes, in_ch, sn)
        init_weights(self, config.init_std)

    def forward(self, x: Tensor, labels: Tensor) -> Tensor:
        if not self.projection:
            x = torch.cat([x, one_hot_channels(labels, self.config.num_classes, x.shape[-2], x.shape[-1], x.dtype)], dim=1)
        phi = self.features(x).mean(dim=(2, 3))
        out = self.psi(phi).squeeze(1)
        if self.projection:
            out = out + (self.embed(labels) * phi).sum(dim=1)
        return out


# --------------------------------------------------------------------------------------
# 診斷 F0：2014 年的 MLP 生成器與 maxout 判別器
# --------------------------------------------------------------------------------------


class Maxout(nn.Module):
    """Linear(in → units·pieces) 之後對每個單元的 pieces 個線性片取最大值（Goodfellow et al. 2013）。"""

    def __init__(self, in_features: int, units: int, pieces: int) -> None:
        super().__init__()
        self.units, self.pieces = units, pieces
        self.linear = nn.Linear(in_features, units * pieces)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(x).view(x.shape[0], self.units, self.pieces).max(dim=2).values


class MLPGenerator2014(nn.Module):
    """z → 200 ReLU、y → 1000 ReLU、合併 → 1200 ReLU → 影像維度（MNIST 784、CIFAR-10 3,072）sigmoid，隱藏層後 dropout。輸出在 (0, 1)。"""

    output_range = "unit"

    def __init__(self, config: GANConfig) -> None:
        super().__init__()
        self.config = config
        self.z_layer = nn.Linear(config.z_dim, config.mlp_hidden_z)
        self.y_layer = nn.Linear(config.num_classes, config.mlp_hidden_y)
        self.joint = nn.Linear(config.mlp_hidden_z + config.mlp_hidden_y, config.mlp_hidden_joint)
        self.out = nn.Linear(config.mlp_hidden_joint, image_dim(config))
        self.dropout = nn.Dropout(config.dropout)
        init_weights(self, config.init_std)

    def forward(self, z: Tensor, labels: Tensor) -> Tensor:
        y = F.one_hot(labels, self.config.num_classes).to(z.dtype)
        hz = self.dropout(F.relu(self.z_layer(z)))
        hy = self.dropout(F.relu(self.y_layer(y)))
        h = self.dropout(F.relu(self.joint(torch.cat([hz, hy], dim=1))))
        c, size = self.config.in_channels, self.config.image_size
        return torch.sigmoid(self.out(h)).view(-1, c, size, size)


class MaxoutDiscriminator2014(nn.Module):
    """x（[0, 1]）→ maxout 240 × 5、y → maxout 50 × 5、合併 → maxout 240 × 4 → 一個 logit，隱藏層後 dropout。"""

    def __init__(self, config: GANConfig) -> None:
        super().__init__()
        self.config = config
        self.x_layer = Maxout(image_dim(config), *config.maxout_x)
        self.y_layer = Maxout(config.num_classes, *config.maxout_y)
        self.joint = Maxout(config.maxout_x[0] + config.maxout_y[0], *config.maxout_joint)
        self.out = nn.Linear(config.maxout_joint[0], 1)
        self.dropout = nn.Dropout(config.dropout)
        init_weights(self, config.init_std)

    def forward(self, x: Tensor, labels: Tensor) -> Tensor:
        y = F.one_hot(labels, self.config.num_classes).to(x.dtype)
        hx = self.dropout(self.x_layer(x.flatten(1)))
        hy = self.dropout(self.y_layer(y))
        h = self.dropout(self.joint(torch.cat([hx, hy], dim=1)))
        return self.out(h).squeeze(1)


# --------------------------------------------------------------------------------------
# 工廠
# --------------------------------------------------------------------------------------


def build_generator(config: GANConfig) -> nn.Module:
    if config.architecture == "dcgan":
        return Generator(config)
    if config.architecture == "mlp2014":
        return MLPGenerator2014(config)
    raise ValueError(f"未知的 GAN 架構 {config.architecture!r}")


def build_discriminator(config: GANConfig) -> nn.Module:
    if config.architecture == "dcgan":
        return ProjectionDiscriminator(config)
    if config.architecture == "mlp2014":
        return MaxoutDiscriminator2014(config)
    raise ValueError(f"未知的 GAN 架構 {config.architecture!r}")


def spectral_norm_modules(module: nn.Module) -> list[nn.Module]:
    return [m for m in module.modules() if isinstance(m, _SpectralNormMixin)]


__all__ = [
    "ConditionalBatchNorm2d",
    "Generator",
    "MLPGenerator2014",
    "Maxout",
    "MaxoutDiscriminator2014",
    "ProjectionDiscriminator",
    "SNConv2d",
    "SNEmbedding",
    "SNLinear",
    "build_discriminator",
    "build_generator",
    "init_weights",
    "spectral_norm_modules",
]
