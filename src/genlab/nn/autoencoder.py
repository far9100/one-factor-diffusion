# KL 正規化的自編碼器：軸向 C 的第一階段（plan.md §4.4、§4.5）。
"""把影像的邊長減半兩次壓成潛碼，讓擴散在那上面跑（MNIST 是 28×28 → 4×7×7，CIFAR-10 主資料集是 32×32 → 12×8×8）。

為什麼要這一層：擴散的成本幾乎全在「每一步都要對整張影像做一次網路前向」。
把空間邊長減半兩次，在 MNIST 上同一個 U-Net 的每次前向就從 2.824 GFLOPs 降到 0.209——
少 13.5 倍，而步數完全沒變。這就是 LDM 的核心主張，也是軸向 C 要量的東西。

**為什麼是 KL 正規化而不是普通的自編碼器**：擴散假設它的目標分布大致是各向同性的。
沒有任何約束的話，編碼器可以把潛碼推到任意尺度與任意形狀，擴散的雜訊排程就對不上了。
KL 項把後驗拉向 N(0, I)，但權重極小（β_kl = 1e-4）——這裡要的不是一個好的生成式 VAE，
而是一個**重建得夠準、尺度又受控**的壓縮器。權重再大一點，重建就會開始糊，
而 §5 Phase 3 的重建閘門會直接擋下來。

§4.4 明列不做的事：沒有感知損失、沒有判別器、潛碼不量化（不是 VQ）。
那些都會讓「只換了操作空間」這個單一變因不再成立。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genlab.config import AEConfig
from genlab.nn.blocks import normalization


class ResidualBlock(nn.Module):
    """無條件的殘差區塊。

    與 `nn/blocks.py` 的同名類別**不是**同一個東西：那一個必須吃一個條件向量
    （時間步加類別），而自編碼器沒有任何條件——它只是壓縮與還原，不知道也不需要
    知道現在是第幾步或這是哪個類別。硬把 cond_dim = 0 塞進去只會多一個永遠是零的
    線性層，並且讓「這個區塊到底吃不吃條件」變成要看呼叫端才知道的事。
    """

    def __init__(self, channels: int, num_groups: int) -> None:
        super().__init__()
        self.norm1 = normalization(channels, num_groups)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = normalization(channels, num_groups)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + x


class Encoder(nn.Module):
    """影像邊長 → 四分之一邊長（MNIST 28 → 7、CIFAR-10 32 → 8），最後輸出 μ 與 log σ²（§4.4）。

    三個階段：第一個維持輸入的邊長，之後兩個各用 stride-2 卷積把邊長減半。
    每個階段之後接 GroupNorm + SiLU 與一個殘差區塊。
    """

    def __init__(self, config: AEConfig) -> None:
        super().__init__()
        channels = config.channels
        stages: list[nn.Module] = []
        in_ch = config.in_channels
        for index, out_ch in enumerate(channels):
            stride = 1 if index == 0 else 2
            stages += [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1),
                normalization(out_ch, config.num_groups),
                nn.SiLU(),
                ResidualBlock(out_ch, config.num_groups),
            ]
            in_ch = out_ch
        self.stages = nn.Sequential(*stages)
        # 一個 1×1 卷積同時吐出 μ 與 log σ²，所以輸出通道是 2·z_ch。
        self.to_moments = nn.Conv2d(in_ch, 2 * config.z_channels, kernel_size=1)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        moments = self.to_moments(self.stages(x))
        mu, logvar = moments.chunk(2, dim=1)
        return mu, logvar


class Decoder(nn.Module):
    """四分之一邊長 → 影像邊長（MNIST 7 → 28、CIFAR-10 8 → 32），鏡像編碼器。

    最後一層是**線性**的（沒有 tanh）：損失是對已經落在 [-1, 1] 的目標做 MSE，
    加 tanh 只會在飽和區把梯度壓掉，而值域本來就由損失自己拉住（§4.4）。
    """

    def __init__(self, config: AEConfig) -> None:
        super().__init__()
        channels = list(reversed(config.channels))
        self.from_latent = nn.Conv2d(config.z_channels, channels[0], kernel_size=1)

        blocks: list[nn.Module] = []
        for index, ch in enumerate(channels):
            blocks.append(ResidualBlock(ch, config.num_groups))
            blocks.append(normalization(ch, config.num_groups))
            blocks.append(nn.SiLU())
            if index + 1 < len(channels):
                # 最近鄰放大再卷積，與 U-Net 的上採樣同一個作法（§4.4）：
                # 轉置卷積會留下棋盤格紋路，而那在這麼小的影像上特別明顯。
                blocks.append(_UpsampleConv(ch, channels[index + 1]))
        self.blocks = nn.Sequential(*blocks)
        self.to_image = nn.Conv2d(channels[-1], config.in_channels, kernel_size=3, padding=1)

    def forward(self, z: Tensor) -> Tensor:
        return self.to_image(self.blocks(self.from_latent(z)))


class _UpsampleConv(nn.Module):
    """邊長加倍再換通道數。"""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


def kl_divergence(mu: Tensor, logvar: Tensor) -> Tensor:
    """KL(N(μ, σ²) ‖ N(0, I))，**逐張影像**在潛碼維度上加總。

    封閉式：0.5 · Σ(μ² + σ² − 1 − log σ²)。μ = 0 且 log σ² = 0 時每一項都是
    0.5·(0 + 1 − 1 − 0) = 0，也就是後驗恰好等於先驗——這正是單元測試釘住的那個點。

    用 log σ² 而不是 σ 當網路輸出：σ 必須為正，直接輸出它就得再加一個 softplus 之類的
    約束；輸出 log σ² 則整條實數線都合法，而 exp 又保證了正性。
    """
    return 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).flatten(1).sum(dim=1)


class Autoencoder(nn.Module):
    """編碼器加解碼器，外加重參數化取樣。"""

    def __init__(self, config: AEConfig | None = None) -> None:
        super().__init__()
        cfg = config if config is not None else AEConfig()
        self.config = cfg
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return self.encoder(x)

    def decode(self, z: Tensor) -> Tensor:
        return self.decoder(z)

    @staticmethod
    def reparameterise(
        mu: Tensor, logvar: Tensor, generator: torch.Generator | None = None
    ) -> Tensor:
        """z = μ + σ·ε。

        雜訊由呼叫端的 generator 抽出，訓練才由種子決定（§2.3 第 3 條）。
        取樣的是後驗而不是均值——解碼器必須學會處理「均值附近的一整片區域」，
        因為擴散在推論時交給它的潛碼絕不會恰好落在某個訓練影像的均值上。
        """
        std = (0.5 * logvar).exp()
        noise = torch.randn(mu.shape, generator=generator, device=mu.device, dtype=mu.dtype)
        return mu + std * noise

    def forward(
        self, x: Tensor, generator: torch.Generator | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterise(mu, logvar, generator)
        return self.decode(z), mu, logvar


def ae_loss(
    reconstruction: Tensor, target: Tensor, mu: Tensor, logvar: Tensor, beta_kl: float
) -> tuple[Tensor, dict]:
    """§4.4 的損失：逐張影像把 MSE 在像素上加總，加上 β_kl 倍的 KL，最後對批次取平均。

    為什麼是「加總」而不是「平均」：兩者只差一個常數，但那個常數決定了重建項與 KL 項的
    相對權重。§4.4 把 β_kl = 1e-4 定成 protocol constant，而那個數字只有在
    「像素加總對潛碼加總」這個慣例下才有意義。
    """
    per_image_mse = (reconstruction - target).pow(2).flatten(1).sum(dim=1)
    per_image_kl = kl_divergence(mu, logvar)
    loss = (per_image_mse + beta_kl * per_image_kl).mean()
    # 回報用的三個數先 detach：它們只是拿來印與記錄的，留著計算圖會讓
    # `float()` 發出警告，也讓呼叫端有機會不小心把它們接回反向傳播。
    return loss, {
        "mse": float(per_image_mse.mean().detach()),
        "kl": float(per_image_kl.mean().detach()),
        "loss": float(loss.detach()),
    }


__all__ = ["Autoencoder", "Decoder", "Encoder", "ResidualBlock", "ae_loss", "kl_divergence"]
