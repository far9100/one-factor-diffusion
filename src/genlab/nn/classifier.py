# 分類器 CNN：judge、TSTR／TRTS 的分類器，以及 FD／PRDC 的特徵空間。
"""同一個架構身兼三職（plan.md §4.4、§4.7）。

1. **judge**：在完整真實訓練集上訓練一次，測試準確率要過設定裡的門檻（MNIST 是 99%；
   CIFAR-10 主資料集是 0.80，先導與 Phase 12 只記錄不擋）。TRTS 用它來
   判斷生成影像「像不像它被要求的那個類別」。
2. **TSTR 的分類器**：每個 cell 從頭訓練一個新的，只看生成影像，再到真實測試集上評估。
   這是主要指標——如果生成資料能教會分類器辨識真實影像的類別，那它就抓到了真實分布的
   判別性結構。
3. **特徵空間**：judge 在 eval 模式下、ReLU 之後的 256 維激活，就是 FD 與 PRDC 的空間。

第三點有個必須說清楚的代價：TRTS、FD、density、coverage 四個數字共用同一個網路，
因此共用同一個失效模式。§1.3 說的「獨立訓練的編碼器」是指獨立於**生成器**，
不是獨立於 TRTS。表格的 caption 要寫明這件事。

池化只做兩次（MNIST 是 28 → 14 → 7，CIFAR-10 是 32 → 16 → 8），第三個 block 維持那個大小。在 MNIST 上三次池化會得到 3×3，
再 adaptive pool 到 4×4 等於上採樣：不增加任何資訊，卻讓這個 256 維空間
實際是從 3×3 導出的——而每個矩陣每一格的 FD 與 PRDC 都活在這個空間裡（Phase 9 另在四個空間裡重打分 MNIST 的兩個矩陣，§4.7 第 6 項）。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from genlab.config import ClassifierConfig


class Classifier(nn.Module):
    """三個卷積 block 加兩層全連接。"""

    def __init__(self, config: ClassifierConfig | None = None) -> None:
        super().__init__()
        cfg = config if config is not None else ClassifierConfig()
        self.config = cfg

        layers: list[nn.Module] = []
        in_ch = cfg.in_channels  # MNIST 1、CIFAR-10 3（Phase 11）；兩次池化後都在 1/4 邊長上接 adaptive pool
        for ch, pool in zip(cfg.channels, cfg.pool_after):
            layers += [
                nn.Conv2d(in_ch, ch, kernel_size=3, padding=1),
                # 這裡用 BatchNorm 沒有擴散網路那些問題：分類器的每個 batch 都是
                # 同分布的影像，而且訓練與推論的 batch 大小相近。
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True),
            ]
            if pool:
                layers.append(nn.MaxPool2d(2))
            in_ch = ch
        self.features = nn.Sequential(*layers)

        self.pool = nn.AdaptiveAvgPool2d(cfg.adaptive_size)
        flat = cfg.channels[-1] * cfg.adaptive_size * cfg.adaptive_size
        self.fc1 = nn.Linear(flat, cfg.feature_dim)
        self.dropout = nn.Dropout(cfg.dropout)
        self.fc2 = nn.Linear(cfg.feature_dim, cfg.num_classes)

    def embed(self, x: Tensor) -> Tensor:
        """回傳 256 維特徵（ReLU 之後、dropout 之前）。

        dropout 之前取值，是因為特徵空間必須是決定性的：FD 與 PRDC 要在同一組
        影像上重複計算而得到同一個答案。呼叫端仍應把模型切到 eval，
        否則 BatchNorm 會用當批統計量而讓特徵隨批次組成而變。
        """
        h = self.pool(self.features(x))
        return torch.relu(self.fc1(h.flatten(1)))

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.dropout(self.embed(x)))

    @property
    def feature_dim(self) -> int:
        return self.config.feature_dim


@torch.no_grad()
def predict(model: Classifier, images: Tensor, batch_size: int = 512) -> Tensor:
    """分批推論，回傳預測類別。"""
    model.eval()
    out: list[Tensor] = []
    for start in range(0, images.shape[0], batch_size):
        chunk = images[start : start + batch_size]
        out.append(model(chunk).argmax(dim=1))
    return torch.cat(out)


@torch.no_grad()
def embed(model: Classifier, images: Tensor, batch_size: int = 512) -> Tensor:
    """分批抽取 256 維特徵。"""
    model.eval()
    out: list[Tensor] = []
    for start in range(0, images.shape[0], batch_size):
        out.append(model.embed(images[start : start + batch_size]))
    return torch.cat(out)


def accuracy(predictions: Tensor, targets: Tensor) -> float:
    return float((predictions == targets).float().mean())


def per_class_accuracy(predictions: Tensor, targets: Tensor, num_classes: int = 10) -> list[float]:
    result: list[float] = []
    for c in range(num_classes):
        mask = targets == c
        result.append(float((predictions[mask] == c).float().mean()) if bool(mask.any()) else float("nan"))
    return result


def confusion_matrix(predictions: Tensor, targets: Tensor, num_classes: int = 10) -> list[list[int]]:
    """列是真實類別、行是預測類別。"""
    matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64, device=predictions.device)
    index = targets * num_classes + predictions
    matrix.view(-1).scatter_add_(0, index, torch.ones_like(index))
    return matrix.cpu().tolist()


__all__ = [
    "Classifier",
    "accuracy",
    "confusion_matrix",
    "embed",
    "per_class_accuracy",
    "predict",
]
