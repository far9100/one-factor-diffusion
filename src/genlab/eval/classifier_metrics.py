# 分類器的訓練配方，judge 與每個 cell 的 TSTR 分類器共用（plan.md §4.5、§4.7）。
"""一份配方服務兩個用途。

judge 與 TSTR 的分類器架構相同、優化器相同、epoch 數相同，差別只在「看的是哪一批
影像」與「用哪個種子」。共用同一個函式不只是省程式碼：如果 TSTR 的訓練配方
和真實天花板的配方有任何一點不同，那條天花板就不是天花板，
「生成資料離真實資料還有多遠」這個問題也就失去了刻度。

Phase 2 會在本檔加上 TSTR 與 TRTS 的量測函式；Phase 1 只需要訓練本身。
"""

from __future__ import annotations

import torch
from torch import Tensor

from genlab.config import ClassifierConfig
from genlab.data import Split, iter_batches
from genlab.nn.classifier import Classifier
from genlab.utils import seed_everything


def train_classifier(
    split: Split,
    *,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    device: torch.device | str,
    cosine_decay: bool = True,
    config: ClassifierConfig | None = None,
    verbose: bool = False,
) -> tuple[Classifier, dict]:
    """訓練一個分類器，回傳 (模型, 訓練摘要)。

    先播種再建構模型，初始化才由種子決定——與擴散訓練是同一個理由，
    而且 TSTR 的分數會直接受初始化影響，所以這裡更不能馬虎。

    cosine decay 而非固定學習率：20 個 epoch 的預算下，末期把學習率降下來
    能穩定地多拿到幾個 0.1 個百分點，而 TSTR 的差異往往就在這個量級。
    """
    device = torch.device(device)
    seed_everything(seed)

    model = Classifier(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if cosine_decay else None
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)

    split = split.to(device)
    losses: list[float] = []

    model.train()
    for epoch in range(epochs):
        epoch_losses: list[float] = []
        for images, labels in iter_batches(split, batch_size, generator=generator, drop_last=False):
            logits = model(images)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
        if scheduler is not None:
            scheduler.step()
        mean_loss = sum(epoch_losses) / max(len(epoch_losses), 1)
        losses.append(mean_loss)
        if verbose:
            print(f"  epoch {epoch + 1}/{epochs}  loss {mean_loss:.5f}", flush=True)

    model.eval()
    return model, {"epochs": epochs, "final_loss": losses[-1] if losses else None, "epoch_losses": losses}


@torch.no_grad()
def evaluate_classifier(model: Classifier, split: Split, batch_size: int = 512) -> dict:
    """在一個切分上評估，回傳整體與逐類準確率以及混淆矩陣。"""
    from genlab.nn.classifier import accuracy, confusion_matrix, per_class_accuracy, predict

    device = next(model.parameters()).device
    split = split.to(device)
    predictions = predict(model, split.images, batch_size)
    return {
        "accuracy": accuracy(predictions, split.labels),
        "per_class": per_class_accuracy(predictions, split.labels),
        "confusion": confusion_matrix(predictions, split.labels),
    }


__all__ = ["evaluate_classifier", "train_classifier"]
