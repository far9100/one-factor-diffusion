# reference.py 的 Phase 9 參考列（plan.md §4.7 第 6 項）。
"""`blur_rows` 與 `binarise_shift_row` 是 `blur_shift.json` 與 `binarise_shift.json` 的核心，Phase 9 把它們抽出來給五個
特徵空間共用；`train_judge_network` 是 `--judge` 與 `--robust-spaces` 共用的 judge 配方。這裡守三件事：
每個 σ 都有一列、兩半由固定的種子鍵切出；只有分類器空間記準確率；judge 配方用的是呼叫端給的種子與架構。
正式資料上的版本是 `--robust-spaces` 寫進協定 judge 參考檔的 `protocol_agreement`（對 `results/reference/` 的差）。
"""

from __future__ import annotations

import torch

from conftest import load_script
from genlab.config import ClassifierConfig, smoke_profile
from genlab.data import Split
from genlab.eval import feature_spaces
from genlab.nn.classifier import Classifier

reference = load_script("reference")


def _split(fake) -> Split:
    return Split(images=fake.images, labels=fake.labels)


def _pca(fake) -> feature_spaces.PixelPCASpace:
    fitted = feature_spaces.fit_pixel_pca(fake.images, n_components=16)
    return feature_spaces.PixelPCASpace(fitted["mean"], fitted["components"]).eval()


def test_blur_rows_cover_every_sigma_and_only_classifier_spaces_record_accuracy(fake_train) -> None:
    cfg = smoke_profile().evaluation
    split = _split(fake_train)
    rows, half = reference.blur_rows(_pca(fake_train), split, cfg, classifier=False)
    assert [row["sigma"] for row in rows] == [0.0, *reference.BLUR_SIGMAS]
    assert half == len(fake_train) // 2
    assert all("judge_accuracy" not in row for row in rows)
    assert all({"fd", "prdc", "full_ink_fraction", "mid_tone_fraction"} <= set(row) for row in rows)
    assert rows[-1]["fd"] > rows[0]["fd"]  # σ = 2 的模糊一定比原樣離參考半遠

    again, _ = reference.blur_rows(_pca(fake_train), split, cfg, classifier=False)
    assert [row["fd"] for row in again] == [row["fd"] for row in rows]  # 兩半由種子鍵決定

    torch.manual_seed(0)
    judge = Classifier(ClassifierConfig()).eval()
    judge_rows, _ = reference.blur_rows(judge, split, cfg, classifier=True)
    assert all(0.0 <= row["judge_accuracy"] <= 1.0 for row in judge_rows)
    # 像素比例與空間無關
    assert [row["mid_tone_fraction"] for row in judge_rows] == [row["mid_tone_fraction"] for row in rows]


def test_binarise_shift_row_uses_the_fixed_seed_key(fake_train) -> None:
    cfg = smoke_profile().evaluation
    split = _split(fake_train)
    torch.manual_seed(0)
    judge = Classifier(ClassifierConfig()).eval()
    row = reference.binarise_shift_row(judge, split, cfg, "cpu", classifier=True)
    assert row["seed_key"] == reference.BINARISE_SHIFT_KEY == "reference|binarize|test"
    assert row["n"] == len(fake_train) and row["fd"] > 0.0 and 0.0 <= row["judge_accuracy"] <= 1.0
    assert reference.binarise_shift_row(judge, split, cfg, "cpu", classifier=True)["fd"] == row["fd"]
    assert "judge_accuracy" not in reference.binarise_shift_row(_pca(fake_train), split, cfg, "cpu", classifier=False)


def test_train_judge_network_uses_the_given_seed_and_architecture(monkeypatch, fake_train, fake_test) -> None:
    profile = smoke_profile()
    splits = {"train": _split(fake_train), "test": _split(fake_test)}
    monkeypatch.setattr(reference, "load_split", lambda name, device=None: splits[name])
    captured: dict = {}
    real_train_classifier = reference.train_classifier

    def spy(split, **kwargs):
        captured.update(kwargs)
        return real_train_classifier(split, **{**kwargs, "epochs": 1, "verbose": False})

    monkeypatch.setattr(reference, "train_classifier", spy)
    config = feature_spaces.classifier_config("judge_f64", profile)
    model, record = reference.train_judge_network(profile, "cpu", seed=7, classifier_config=config)
    assert captured["seed"] == 7 and captured["config"].feature_dim == 64
    assert model.feature_dim == 64
    assert {"test_accuracy", "train_accuracy", "train_seconds", "params", "final_loss"} <= set(record)


def test_robust_spaces_is_its_own_flag_and_not_part_of_all(monkeypatch) -> None:
    called: list[str] = []
    for name in ("build_judge", "build_ceiling", "build_floors", "build_sanity", "build_binarise", "build_probe_null",
                 "build_blur", "build_robust_spaces"):
        monkeypatch.setattr(reference, name, lambda profile, device, _name=name: called.append(_name) or 0)
    monkeypatch.setattr(reference.sys, "argv", ["reference.py", "--all", "--smoke"])
    assert reference.main() == 0
    assert "build_robust_spaces" not in called and "build_blur" in called
    called.clear()
    monkeypatch.setattr(reference.sys, "argv", ["reference.py", "--robust-spaces", "--smoke"])
    assert reference.main() == 0
    assert called == ["build_robust_spaces"]
