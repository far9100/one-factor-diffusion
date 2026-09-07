# 分類器與其訓練配方的測試。
"""這個網路身兼 judge、TSTR 分類器與 FD／PRDC 的特徵空間，所以三種用法都要測。

特徵空間的決定性尤其關鍵：FD 與 PRDC 要在同一組影像上重複計算而得到同一個答案。
若忘了切 eval，BatchNorm 會改用當批統計量，特徵就會隨批次組成而變——
指標仍然會算出一個數字，只是那個數字不可重現。
"""

from __future__ import annotations

import pytest
import torch

from genlab.config import ClassifierConfig
from genlab.data import Split
from genlab.eval.classifier_metrics import evaluate_classifier, train_classifier
from genlab.nn.classifier import (
    Classifier,
    accuracy,
    confusion_matrix,
    embed,
    per_class_accuracy,
    predict,
)


def _split(fake) -> Split:
    return Split(images=fake.images, labels=fake.labels)


# --------------------------------------------------------------------------------------
# 架構
# --------------------------------------------------------------------------------------


def test_forward_and_embed_shapes() -> None:
    model = Classifier().eval()
    x = torch.randn(4, 1, 28, 28)
    with torch.no_grad():
        assert model(x).shape == (4, 10)
        assert model.embed(x).shape == (4, 256)


def test_pooling_happens_only_twice() -> None:
    """三次池化會得到 3×3，再 adaptive pool 到 4×4 就是上採樣。"""
    model = Classifier().eval()
    with torch.no_grad():
        features = model.features(torch.randn(2, 1, 28, 28))
    assert features.shape == (2, 128, 7, 7)
    assert model.config.channels[-1] * model.config.adaptive_size**2 == 2048


def test_embed_is_non_negative_because_it_is_after_relu() -> None:
    model = Classifier().eval()
    with torch.no_grad():
        features = model.embed(torch.randn(8, 1, 28, 28))
    assert float(features.min()) >= 0.0


def test_embed_is_deterministic_in_eval_mode() -> None:
    torch.manual_seed(0)
    model = Classifier().eval()
    x = torch.randn(16, 1, 28, 28)
    with torch.no_grad():
        assert torch.equal(model.embed(x), model.embed(x))
        # 分批與一次算完必須相同，否則 FD 會隨批次大小而變。
        assert torch.allclose(embed(model, x, batch_size=4), embed(model, x, batch_size=16), atol=1e-6)


def test_embed_depends_on_the_input() -> None:
    torch.manual_seed(0)
    model = Classifier().eval()
    with torch.no_grad():
        a = model.embed(torch.randn(4, 1, 28, 28))
        b = model.embed(torch.randn(4, 1, 28, 28))
    assert not torch.allclose(a, b)


def test_config_overrides_are_honoured() -> None:
    model = Classifier(ClassifierConfig(channels=(8, 16, 32), feature_dim=64)).eval()
    with torch.no_grad():
        assert model.embed(torch.randn(2, 1, 28, 28)).shape == (2, 64)


# --------------------------------------------------------------------------------------
# 指標輔助函式
# --------------------------------------------------------------------------------------


def test_accuracy_and_per_class() -> None:
    preds = torch.tensor([0, 1, 1, 3])
    targets = torch.tensor([0, 1, 2, 3])
    assert accuracy(preds, targets) == pytest.approx(0.75)
    per_class = per_class_accuracy(preds, targets)
    assert per_class[0] == 1.0
    assert per_class[1] == 1.0
    assert per_class[2] == 0.0
    assert per_class[3] == 1.0
    # 沒有樣本的類別回傳 nan，而不是 0——0 會被平均進去而低估。
    assert per_class[9] != per_class[9]


def test_confusion_matrix_rows_are_truth() -> None:
    preds = torch.tensor([0, 1, 1, 1])
    targets = torch.tensor([0, 1, 1, 2])
    matrix = confusion_matrix(preds, targets)
    assert matrix[0][0] == 1
    assert matrix[1][1] == 2
    assert matrix[2][1] == 1  # 真實 2、被預測為 1
    assert sum(sum(row) for row in matrix) == 4


# --------------------------------------------------------------------------------------
# 訓練配方
# --------------------------------------------------------------------------------------


def test_classifier_learns_the_fixture(fake_train, fake_test) -> None:
    """fixture 的每個類別是一個固定模板加雜訊，所以少量 epoch 就該學得起來。

    這條同時保護 TSTR：如果訓練配方本身有問題（學習率、標籤對齊、損失），
    每個 cell 的 TSTR 都會偏低，而那看起來會像「生成品質不好」。
    """
    model, summary = train_classifier(
        _split(fake_train), epochs=6, lr=1e-3, batch_size=32, seed=0, device="cpu"
    )
    result = evaluate_classifier(model, _split(fake_test))
    assert result["accuracy"] > 0.9, f"配方學不起來，準確率只有 {result['accuracy']}"
    assert summary["final_loss"] < summary["epoch_losses"][0]


def test_training_is_deterministic_for_the_same_seed(fake_train, fake_test) -> None:
    a, _ = train_classifier(_split(fake_train), epochs=2, lr=1e-3, batch_size=32, seed=5, device="cpu")
    b, _ = train_classifier(_split(fake_train), epochs=2, lr=1e-3, batch_size=32, seed=5, device="cpu")
    test = _split(fake_test)
    assert evaluate_classifier(a, test)["accuracy"] == evaluate_classifier(b, test)["accuracy"]
    assert torch.allclose(predict(a, test.images).float(), predict(b, test.images).float())


def test_different_seeds_give_different_models(fake_train, fake_test) -> None:
    a, _ = train_classifier(_split(fake_train), epochs=1, lr=1e-3, batch_size=32, seed=1, device="cpu")
    b, _ = train_classifier(_split(fake_train), epochs=1, lr=1e-3, batch_size=32, seed=2, device="cpu")
    same = all(
        torch.equal(pa, pb) for pa, pb in zip(a.state_dict().values(), b.state_dict().values())
    )
    assert not same


def test_evaluate_returns_every_key(fake_train, fake_test) -> None:
    model, _ = train_classifier(_split(fake_train), epochs=1, lr=1e-3, batch_size=32, seed=0, device="cpu")
    result = evaluate_classifier(model, _split(fake_test))
    assert set(result) == {"accuracy", "per_class", "confusion"}
    assert len(result["per_class"]) == 10
    assert len(result["confusion"]) == 10 and len(result["confusion"][0]) == 10
