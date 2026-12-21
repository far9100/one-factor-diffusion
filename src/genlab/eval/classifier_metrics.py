# 分類器的訓練配方，judge 與每個 cell 的 TSTR 分類器共用（plan.md §4.5、§4.7）。
"""一份配方服務兩個用途。

judge 與 TSTR 的分類器架構相同、優化器相同、epoch 數相同，差別只在「看的是哪一批
影像」與「用哪個種子」。共用同一個函式不只是省程式碼：如果 TSTR 的訓練配方
和真實天花板的配方有任何一點不同，那條天花板就不是天花板，
「生成資料離真實資料還有多遠」這個問題也就失去了刻度。

TSTR 與 TRTS 兩個量測函式也放在這裡，因為它們就是這份配方的兩種用法：
TSTR 用生成資料訓練、真實資料測試（生成資料夠不夠好教會一個分類器），
TRTS 用真實資料訓練的 judge 去讀生成資料（生成的影像像不像它自稱的那個類別）。
兩者一起看才分得開「畫得像但畫錯類別」與「類別對但畫得糊」。
"""

from __future__ import annotations

import torch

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
    # 批次順序用自己的 generator，同樣由 `seed` 決定：同一個種子重訓，看到的資料順序也相同。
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


def tstr(
    generated: Split,
    real_test: Split,
    *,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    device: torch.device | str,
    cosine_decay: bool = True,
    config: ClassifierConfig | None = None,
) -> dict:
    """TSTR：用生成集合訓練一個全新的分類器，在真實測試集上評估（§4.7 第 1 項）。

    這是本專案的主指標。它問的不是「影像看起來像不像」，而是「這批生成資料能不能
    取代真實資料去教會一個分類器」——一個生成器就算把十個類別畫得都很漂亮，
    只要類別之間的條件分布錯了，TSTR 就會掉下來。

    `train_accuracy` 是同一個分類器在**它自己的訓練資料**（也就是生成集合）上的準確率。
    它與 TSTR 的差就是泛化落差（F1 的第六個面板）：落差大代表生成集合內部好學但
    與真實資料對不上，那是分布偏移而不是資料不夠。
    """
    model, _ = train_classifier(
        generated,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        seed=seed,
        device=device,
        cosine_decay=cosine_decay,
        config=config,
    )
    result = evaluate_classifier(model, real_test)
    result["train_accuracy"] = evaluate_classifier(model, generated)["accuracy"]
    return result


@torch.no_grad()
def trts(judge: Classifier, generated: Split, *, max_errors: int = 48) -> dict:
    """TRTS：用真實資料訓練好的 judge 去讀生成集合，條件標籤當作正確答案（§4.7 第 2 項）。

    與 TSTR 互補：TSTR 低可能是生成資料太少變化、也可能是類別錯亂，TRTS 能把後者分出來。
    混淆矩陣的列是**要求的類別**、行是 judge 的判斷，所以「叫它畫 4 卻畫成 9」
    會出現在固定的位置，而不只是被算進一個總數。

    `errors` 記下最多 `max_errors` 筆被判錯的影像索引，供 V11 的失敗圖廊使用；
    這裡只記索引，圖由 `figures.py` 畫。
    """
    from genlab.nn.classifier import accuracy, confusion_matrix, per_class_accuracy, predict

    device = next(judge.parameters()).device
    split = generated.to(device)
    predictions = predict(judge, split.images)

    wrong = (predictions != split.labels).nonzero(as_tuple=True)[0]
    errors = [
        [int(i), int(split.labels[i]), int(predictions[i])] for i in wrong[:max_errors].cpu()
    ]
    return {
        "accuracy": accuracy(predictions, split.labels),
        "per_class": per_class_accuracy(predictions, split.labels),
        # `confusion_matrix(predictions, targets)` 的列是 targets、行是 predictions，
        # 而 §4.8 要的正是「列 = 要求的類別、行 = judge 的判斷」，所以 targets 傳標籤。
        # 兩個引數對調會得到轉置矩陣——形狀一樣、對角線一樣，只有非對角的方向反了，
        # 而那正是這個矩陣唯一要回答的問題。
        "confusion": confusion_matrix(predictions, split.labels),
        "errors": errors,
    }


def load_judge(config: ClassifierConfig, path, device: torch.device | str) -> Classifier:
    """載入 §4.7 的 judge：真實資料訓練、所有分類指標與特徵空間都靠它。

    集中在這裡而不是各腳本自己 `torch.load`，是為了讓「judge 一定要在 eval 模式」
    這件事只需要正確一次。BatchNorm 在 train 模式下會用當批統計量，
    特徵就會隨批次組成而變——FD 與 PRDC 於是變成不可重現的數字。
    """
    payload = torch.load(path, map_location=device, weights_only=False)
    model = Classifier(config).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model


__all__ = ["evaluate_classifier", "load_judge", "train_classifier", "trts", "tstr"]
