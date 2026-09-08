# TSTR 與 TRTS 的測試（plan.md §4.7 第 1、2 項、§5 Phase 2 任務 2）。
"""兩個指標都用「已知答案」的資料釘住，而不是只檢查值域。

TSTR 對真實資料的複本應該接近真實天花板、對打亂標籤的資料應該掉到亂猜的 10%。
中間任何實作錯誤（標籤接錯、訓練集與測試集弄反、分類器沒真的重新訓練）
都會讓這兩端至少有一端失守。
"""

from __future__ import annotations

import pytest
import torch

from genlab.config import ClassifierConfig
from genlab.data import Split
from genlab.eval.classifier_metrics import train_classifier, trts, tstr


def _split(fake) -> Split:
    return Split(images=fake.images, labels=fake.labels)


def _judge(fake_train):
    model, _ = train_classifier(
        _split(fake_train), epochs=8, lr=1e-3, batch_size=32, seed=12345,
        device="cpu", config=ClassifierConfig(),
    )
    return model


# --------------------------------------------------------------------------------------
# TSTR
# --------------------------------------------------------------------------------------


def test_tstr_on_a_copy_of_real_data_is_high(fake_train, fake_test) -> None:
    """生成集合就是真實資料時，TSTR 應該接近「真實天花板」那一端。"""
    out = tstr(
        _split(fake_train), _split(fake_test),
        epochs=8, lr=1e-3, batch_size=32, seed=0, device="cpu", config=ClassifierConfig(),
    )
    assert out["accuracy"] > 0.8
    assert len(out["per_class"]) == 10
    assert len(out["confusion"]) == 10


def test_tstr_with_shuffled_labels_collapses_to_chance(fake_train, fake_test) -> None:
    """標籤打亂後，生成資料與類別之間再無關聯，TSTR 必須掉到亂猜的水準。

    這一端才是真正的守門人：只測「複本很高」的話，一個把標籤忽略掉、
    永遠輸出多數類別的實作也可能矇混過去。
    """
    generator = torch.Generator().manual_seed(0)
    shuffled = Split(
        images=fake_train.images,
        labels=fake_train.labels[torch.randperm(len(fake_train), generator=generator)],
    )
    out = tstr(
        shuffled, _split(fake_test),
        epochs=8, lr=1e-3, batch_size=32, seed=0, device="cpu", config=ClassifierConfig(),
    )
    assert out["accuracy"] < 0.35


def test_tstr_reports_its_own_training_accuracy(fake_train, fake_test) -> None:
    """`train_accuracy` 是分類器在生成集合上的準確率，用來算 F1 的泛化落差。"""
    out = tstr(
        _split(fake_train), _split(fake_test),
        epochs=8, lr=1e-3, batch_size=32, seed=0, device="cpu", config=ClassifierConfig(),
    )
    assert set(out) == {"accuracy", "per_class", "confusion", "train_accuracy"}
    # 在自己的訓練資料上不會比在沒看過的資料上差。
    assert out["train_accuracy"] >= out["accuracy"] - 0.05


# --------------------------------------------------------------------------------------
# TRTS
# --------------------------------------------------------------------------------------


def test_trts_on_real_data_matches_the_judge_accuracy(fake_train) -> None:
    judge = _judge(fake_train)
    out = trts(judge, _split(fake_train))
    assert out["accuracy"] > 0.8
    assert set(out) == {"accuracy", "per_class", "confusion", "errors"}


def test_trts_with_shuffled_labels_collapses_to_chance(fake_train) -> None:
    generator = torch.Generator().manual_seed(1)
    judge = _judge(fake_train)
    shuffled = Split(
        images=fake_train.images,
        labels=fake_train.labels[torch.randperm(len(fake_train), generator=generator)],
    )
    assert trts(judge, shuffled)["accuracy"] < 0.35


def test_trts_confusion_rows_are_the_requested_class(fake_train) -> None:
    """§4.8：列是**要求的類別**、行是 judge 的判斷。

    兩個引數對調會得到轉置矩陣——形狀一樣、對角線一樣、總和一樣，只有非對角的方向
    反了。而「叫它畫 4 卻畫成 9」與「叫它畫 9 卻畫成 4」是兩件不同的事，
    這個矩陣存在的唯一理由就是分開它們。

    做法：拿一個永遠回答 7 的假 judge。要求的類別各佔一列，所以第 c 列的第 7 行
    必須是該類別的張數，其餘為 0。轉置的話會變成第 7 列整排都是數字。
    """
    from genlab.nn.classifier import Classifier

    class _AlwaysSeven(Classifier):
        def forward(self, x):  # noqa: ANN001
            logits = torch.zeros(x.shape[0], 10)
            logits[:, 7] = 1.0
            return logits

    judge = _AlwaysSeven(ClassifierConfig())
    split = _split(fake_train)
    out = trts(judge, split)
    confusion = out["confusion"]
    counts = split.class_counts()

    for c in range(10):
        assert confusion[c][7] == counts[c], f"第 {c} 列的第 7 行應為 {counts[c]}"
        for j in range(10):
            if j != 7:
                assert confusion[c][j] == 0


def test_trts_errors_are_capped_and_in_index_order(fake_train) -> None:
    """`errors` 最多 48 筆、依索引遞增（§4.8，48 就是 V11 畫得下的張數）。"""
    from genlab.nn.classifier import Classifier

    class _AlwaysSeven(Classifier):
        def forward(self, x):  # noqa: ANN001
            logits = torch.zeros(x.shape[0], 10)
            logits[:, 7] = 1.0
            return logits

    judge = _AlwaysSeven(ClassifierConfig())
    out = trts(judge, _split(fake_train), max_errors=48)
    errors = out["errors"]
    assert len(errors) == 48
    assert [e[0] for e in errors] == sorted(e[0] for e in errors)
    for _, requested, predicted in errors:
        assert predicted == 7 and requested != 7
