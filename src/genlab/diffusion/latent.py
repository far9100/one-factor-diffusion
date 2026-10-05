# 潛空間擴散：把任何取樣器搬到自編碼器的潛碼上（plan.md §4.4、§4.6，軸向 C）。
"""擴散完全不知道自己在潛空間裡。

這是軸向 C 能成為「單一變因」的關鍵：`ancestral_sample` 與 `ddim_sample` 都收一個
明確的 `shape`，也都不對輸出做任何 clamp（§4.6），所以把潛碼的形狀（MNIST 是 (B, 4, 7, 7)，CIFAR-10 主資料集是 (B, 12, 8, 8)）傳進去、
把出來的東西解碼，就是全部要做的事。取樣器一行都不用改。

`LatentWrapper` 只負責兩個轉換：

    影像 → encode → 後驗取樣 → × scale_factor → 擴散的目標
    擴散的輸出 → ÷ scale_factor → decode → 像素

`scale_factor` 為什麼必要：擴散的雜訊排程假設目標大致是單位變異的，而編碼器輸出的
潛碼尺度是它自己學出來的。§4.4 把它定成 1/std(z)，在第一階段訓練完後量一次存進 checkpoint。

**這裡不 clamp**（§4.6）。潛碼經 `scale_factor` 之後大致是單位變異，所以有 31.7% 的座標
絕對值大於 1；clamp 到 [-1, 1] 會把它們全部截斷，解碼器拿到殘缺的碼，
軸向 C 就會「看起來就是比較差」——而任何可辨識性檢查都抓不到，因為影像看起來仍然像那個類別。
量化只在 `generate.py` 對**解碼後的像素**做一次。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from genlab.diffusion.cfg import drop_labels
from genlab.nn.autoencoder import Autoencoder


class LatentWrapper:
    """自編碼器的潛空間視角：編碼、縮放、解碼。

    刻意不是 `nn.Module`：它不含任何可訓練參數，只是把一個凍結的自編碼器包起來。
    做成 Module 會讓它出現在 `model.parameters()` 裡，於是擴散的參數量統計、
    optimizer 的參數群組都會把第一階段的權重算進去——而 §4.7 第 5 項要求
    主表的參數欄只算擴散網路本身。
    """

    def __init__(self, autoencoder: Autoencoder, scale_factor: float) -> None:
        self.autoencoder = autoencoder.eval()
        for parameter in self.autoencoder.parameters():
            parameter.requires_grad_(False)
        self.scale_factor = float(scale_factor)

    @property
    def latent_shape(self) -> tuple[int, int, int]:
        """單張樣本的潛碼形狀，供 `generate_set` 的 `sample_shape` 使用：兩次 stride-2，邊長是影像的四分之一（MNIST 7、CIFAR-10 8）。"""
        cfg = self.autoencoder.config
        side = cfg.image_size // 4
        return (cfg.z_channels, side, side)

    @torch.no_grad()
    def encode(
        self, images: Tensor, *, sample: bool = True, generator: torch.Generator | None = None
    ) -> Tensor:
        """影像 → 已縮放的潛碼。

        `sample=True` 取後驗樣本（訓練用），`sample=False` 取均值（重建檢查用）。
        §4.4 規定擴散的目標是**後驗取樣**：解碼器必須學會處理均值附近的一整片區域，
        因為擴散在推論時交給它的潛碼絕不會恰好落在某個訓練影像的均值上。

        全程 `no_grad`：自編碼器是凍結的，編碼器的前向只是在生產目標。
        它仍然算在軸向 C 的 `train_seconds` 裡（§4.4），因為它每一步都要跑。
        """
        mu, logvar = self.autoencoder.encode(images)
        z = Autoencoder.reparameterise(mu, logvar, generator) if sample else mu
        return z * self.scale_factor

    @torch.no_grad()
    def decode(self, latents: Tensor) -> Tensor:
        """已縮放的潛碼 → 像素。取樣器的輸出先除回原本的尺度再解碼。"""
        return self.autoencoder.decode(latents / self.scale_factor)


def load_latent_wrapper(path, config, device: torch.device | str) -> LatentWrapper:
    """從 checkpoint 載入自編碼器與它的 `scale_factor`。

    `scale_factor` 一定跟著 checkpoint 走而不是重算：它是第一階段的產物，
    重算會用到當下的資料順序與種子，而那與訓練時未必相同——
    尺度差一點點不會讓任何東西壞掉，只會讓擴散的目標分布悄悄偏離它訓練時的樣子。
    """
    payload = torch.load(path, map_location=device, weights_only=False)
    model = Autoencoder(config).to(device)
    model.load_state_dict(payload["model"])
    return LatentWrapper(model, payload["scale_factor"])


def latent_loss_fn(wrapper: LatentWrapper, schedule, loss_fn, p_uncond: float, null_index: int):
    """把像素空間的擴散損失包成「先編碼再算」的版本。

    每一個 optimiser step 都重新編碼一次（§4.4 的「on the fly」），而不是先把整個訓練集
    編碼好存起來：後者等於每張影像只有一個固定的後驗樣本，擴散看到的目標分布會比
    真正的後驗窄，解碼器在推論時拿到的碼就落在它沒被訓練過的區域。
    """

    def wrapped(model: nn.Module, images: Tensor, labels: Tensor, generator: torch.Generator) -> Tensor:
        latents = wrapper.encode(images, sample=True, generator=generator)
        dropped = drop_labels(labels, p_uncond, null_index, generator)
        return loss_fn(model, latents, dropped, schedule, generator)

    return wrapped


__all__ = ["LatentWrapper", "latent_loss_fn", "load_latent_wrapper"]
