# MNIST 與 CIFAR-10 的載入、[-1, 1] 與 uint8 的互換、類別平衡子集、以及訓練用的批次迭代。
"""資料層。

三件事在這裡定案，之後所有模組都依賴它們：

1. **數值範圍。** 影像一律是 float32、落在 [-1, 1]，形狀由資料集決定（MNIST 是 (N, 1, 28, 28)，
   CIFAR-10 是 (N, 3, 32, 32)）。擴散的前向過程
   `x_t = √ᾱ_t·x_0 + √(1−ᾱ_t)·ε` 假設 x_0 的尺度與標準常態相當；[0, 1] 會讓訊號有
   非零均值而與雜訊不對稱，[-1, 1] 才是 DDPM 原文的設定。

2. **uint8 是唯一的儲存格式。** 生成集合存成 uint8，再用「和真實資料完全相同的那條
   程式路徑」映回 [-1, 1]。如果生成影像和真實影像走不同的轉換，TSTR 與 FD 量到的
   就會有一部分是量化差異，而不是模型差異。

3. **不經過 DataLoader。** MNIST 只有 47 MB（CIFAR-10 的訓練集是 154 MB），整個 split 常駐記憶體即可。Windows 上
   worker 是 spawn 而非 fork，`num_workers > 0` 每個 epoch 都要重啟行程；每個網路幾十到
   上百個 epoch 下累積開銷可觀，而且多一個再現性表面。這裡用由訓練種子推導的
   permutation 直接切批次（plan.md §0.4 的沉默處決定）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Literal

import torch
from torch import Tensor

from genlab.config import DataConfig, data_config


SplitName = Literal["train", "test"]

# §4.1：MNIST 訓練 60,000、測試 10,000。載入後直接斷言，避免 torchvision 換了介面而沒人發現。
# 其他資料集（Phase 11 的 CIFAR-10）的大小在 `config.DataConfig`，`load_split` 依工作目錄的資料集斷言。
EXPECTED_SIZES: dict[str, int] = {"train": 60_000, "test": 10_000}

DEFAULT_ROOT = Path("data")


@dataclass(frozen=True)
class Split:
    """一個資料切分：影像與標籤。

    影像 (N, C, H, W) float32 落在 [-1, 1]，形狀是工作目錄資料集的（MNIST (1, 28, 28)、CIFAR-10 (3, 32, 32)）；
    標籤 (N,) int64 落在 0..9。
    """

    images: Tensor
    labels: Tensor

    def __post_init__(self) -> None:
        expected = data_config().image_shape
        if self.images.ndim != 4 or tuple(self.images.shape[1:]) != expected:
            raise ValueError(f"影像形狀應為 (N, {', '.join(map(str, expected))})，收到 {tuple(self.images.shape)}")
        if self.labels.ndim != 1 or self.labels.shape[0] != self.images.shape[0]:
            raise ValueError("影像與標籤的數量不一致")
        if self.labels.dtype != torch.int64:
            raise ValueError(f"標籤應為 int64，收到 {self.labels.dtype}")

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def to(self, device: torch.device | str) -> "Split":
        return Split(images=self.images.to(device), labels=self.labels.to(device))

    def class_counts(self) -> list[int]:
        return torch.bincount(self.labels.cpu(), minlength=10).tolist()


# --------------------------------------------------------------------------------------
# uint8 互換（唯一的一條路徑）
# --------------------------------------------------------------------------------------


def from_uint8(images: Tensor) -> Tensor:
    """uint8 的 0..255 映到 float32 的 [-1, 1]。

    真實資料（MNIST 與 CIFAR-10）本來就是 uint8，所以這條路徑同時服務真實資料與生成資料——
    這正是重點：兩邊必須經過同一個映射，否則量化差異會混進指標裡。
    """
    if images.dtype != torch.uint8:
        raise TypeError(f"預期 uint8，收到 {images.dtype}")
    return images.to(torch.float32).div_(255.0).mul_(2.0).sub_(1.0)


def to_uint8(images: Tensor) -> Tensor:
    """[-1, 1] 的 float 映回 uint8。

    這裡才是 clamp 發生的地方（§4.6）：取樣器本身不 clamp，因為對潛空間取樣器來說
    輸出是潛碼而不是像素，clamp 會截斷掉三成的座標。
    """
    scaled = images.detach().to(torch.float32).add(1.0).mul(127.5)
    return scaled.round_().clamp_(0.0, 255.0).to(torch.uint8)


# --------------------------------------------------------------------------------------
# 載入
# --------------------------------------------------------------------------------------


def load_split(
    split: SplitName,
    *,
    root: str | Path = DEFAULT_ROOT,
    download: bool = True,
    device: torch.device | str | None = None,
) -> Split:
    """載入工作目錄資料集的一個切分：倉庫根目錄是 MNIST，`runs/` 下標記為 CIFAR-10 的三個執行目錄是 CIFAR-10（plan.md §3.2、§4.1）。

    以下說明 MNIST 的作法；CIFAR-10 見 `_load_cifar10`。

    直接用 `torchvision.datasets.MNIST`，不自己實作鏡像回退：現行 torchvision 的
    `MNIST.mirrors` 已經把可靠的 ossci 鏡像排在第一、yann.lecun.com 排第二，
    且 `resources` 內建四個檔案的 md5 並在下載時驗證——§4.1 要求的「fallback mirrors,
    md5-verified」預設就已滿足，重寫一遍只會多一份會漂移的複本。

    這裡用 `.data` / `.targets` 取整批 uint8 張量，而不是逐項走 PIL：
    60,000 次 PIL 轉換既慢又沒有必要。
    """
    data = data_config()
    if data.name == "cifar10":
        return _load_cifar10(split, root=Path(root), download=download, device=device, data=data)

    from torchvision.datasets import MNIST

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    try:
        dataset = MNIST(root=str(root), train=(split == "train"), download=download)
    except Exception as exc:  # noqa: BLE001 - 下載失敗要給出可行動的訊息
        raise RuntimeError(
            f"無法取得 MNIST 的 {split} 切分（root={root}）。"
            f"torchvision 會依序嘗試 {list(MNIST.mirrors)}；若兩個鏡像都不通，"
            "請手動把四個 .gz 放進 data/MNIST/raw/ 後再以 download=False 重跑。"
            f"原始錯誤：{type(exc).__name__}: {exc}"
        ) from exc

    raw_images: Tensor = dataset.data  # (N, 28, 28) uint8
    labels: Tensor = dataset.targets.to(torch.int64)

    expected = EXPECTED_SIZES[split]
    if raw_images.shape[0] != expected:
        raise RuntimeError(f"{split} 切分應有 {expected} 筆，實際 {raw_images.shape[0]} 筆")

    images = from_uint8(raw_images.unsqueeze(1))
    result = Split(images=images, labels=labels)
    return result.to(device) if device is not None else result


def _load_cifar10(
    split: SplitName, *, root: Path, download: bool, device: torch.device | str | None, data: DataConfig
) -> Split:
    """CIFAR-10 的一個切分（Phase 11）。

    torchvision 的 `CIFAR10` 下載時驗證 md5；`.data` 是 (N, 32, 32, 3) 的 uint8 numpy 陣列（通道在最後），
    `.targets` 是 Python list。這裡轉成 (N, 3, 32, 32) 的張量，再走與 MNIST、與生成集合相同的 `from_uint8`。
    不做任何資料增強（作者 2026-09-16 的決定）：翻轉與裁切會同時改變天花板與每一格。
    """
    from torchvision.datasets import CIFAR10

    root.mkdir(parents=True, exist_ok=True)
    try:
        dataset = CIFAR10(root=str(root), train=(split == "train"), download=download)
    except Exception as exc:  # noqa: BLE001 - 下載失敗要給出可行動的訊息
        raise RuntimeError(
            f"無法取得 CIFAR-10 的 {split} 切分（root={root}）。torchvision 從 {CIFAR10.url} 下載並驗證 md5；"
            f"若網路不通，請手動把 {CIFAR10.filename} 放進 {root} 後以 download=False 重跑。"
            f"原始錯誤：{type(exc).__name__}: {exc}"
        ) from exc

    raw_images = torch.from_numpy(dataset.data).permute(0, 3, 1, 2).contiguous()  # (N, 3, 32, 32) uint8
    labels = torch.tensor(dataset.targets, dtype=torch.int64)

    expected = data.train_size if split == "train" else data.test_size
    if raw_images.shape[0] != expected:
        raise RuntimeError(f"{split} 切分應有 {expected} 筆，實際 {raw_images.shape[0]} 筆")

    result = Split(images=from_uint8(raw_images), labels=labels)
    return result.to(device) if device is not None else result


# --------------------------------------------------------------------------------------
# 子集
# --------------------------------------------------------------------------------------


def per_class_subset(split: Split, n_per_class: int, seed: int) -> Split:
    """取一個類別平衡、由種子決定的子集（§4.1）。

    真實天花板就是靠這個函式取樣的：每類 1000 張真實影像，用和生成集合完全相同的
    TSTR 配方訓練，得出「同樣資料量下真實資料能到哪」。所以平衡與決定性都是必要的——
    類別不平衡會讓天花板偏低，不決定性會讓它無法重現。
    """
    if n_per_class <= 0:
        raise ValueError(f"n_per_class 必須為正，收到 {n_per_class}")

    generator = torch.Generator().manual_seed(int(seed))
    labels_cpu = split.labels.cpu()

    chosen: list[Tensor] = []
    for class_index in range(10):
        pool = torch.nonzero(labels_cpu == class_index, as_tuple=False).flatten()
        if pool.numel() < n_per_class:
            raise ValueError(f"類別 {class_index} 只有 {pool.numel()} 筆，不足 {n_per_class} 筆")
        picked = pool[torch.randperm(pool.numel(), generator=generator)[:n_per_class]]
        chosen.append(picked)

    # 依序串接會讓標籤成為排序好的區塊；打散一次，避免任何依賴輸入順序的下游程式
    # （例如沒有 shuffle 的批次切分）看到病態的類別排列。
    index = torch.cat(chosen)
    index = index[torch.randperm(index.numel(), generator=generator)]
    index = index.to(split.labels.device)
    return Split(images=split.images[index], labels=split.labels[index])


# --------------------------------------------------------------------------------------
# 批次迭代
# --------------------------------------------------------------------------------------


def iter_batches(
    split: Split,
    batch_size: int,
    *,
    generator: torch.Generator,
    shuffle: bool = True,
    drop_last: bool = True,
) -> Iterator[tuple[Tensor, Tensor]]:
    """依 permutation 切批次。

    `generator` 由呼叫端從訓練種子建立並在 epoch 之間持續使用，所以整個訓練過程的
    資料順序都由那一個種子決定（§2.3 第 3 條）。`drop_last` 預設為真，這樣
    每個 epoch 的 optimiser 步數固定為 ⌊N / batch⌋，訓練預算才是精確的步數
    （MNIST 是 40 × ⌊60000/128⌋ = 18,720 步，§4.5）。
    """
    n = len(split)
    if shuffle:
        order = torch.randperm(n, generator=generator, device=generator.device)
    else:
        order = torch.arange(n, device=generator.device)
    order = order.to(split.images.device)

    limit = (n // batch_size) * batch_size if drop_last else n
    for start in range(0, limit, batch_size):
        index = order[start : start + batch_size]
        yield split.images[index], split.labels[index]


def steps_per_epoch(n: int, batch_size: int, drop_last: bool = True) -> int:
    return n // batch_size if drop_last else -(-n // batch_size)


__all__ = [
    "DEFAULT_ROOT",
    "EXPECTED_SIZES",
    "Split",
    "from_uint8",
    "iter_batches",
    "load_split",
    "per_class_subset",
    "steps_per_epoch",
    "to_uint8",
]
