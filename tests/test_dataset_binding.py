# 資料集綁定（plan.md §3.2、Phase 11 任務 2）：工作目錄的標記檔決定資料集，倉庫根目錄仍是 MNIST。
"""先導的紀錄與 MNIST 的紀錄靠「在哪個目錄執行」分開。

這一組測試釘住三件事：沒有標記檔就是 MNIST，而且 MNIST 的每一個設定值都沒有變；標記檔寫 CIFAR-10 時，
profile 的形狀跟著換；`GENLAB_DATASET` 與目錄不符時直接報錯——那是防止在錯的目錄裡跑 CIFAR-10 的指令、
靜默覆寫 MNIST 訓練摘要的唯一一道檢查。
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from genlab import config
from genlab.config import (
    CIFAR10_DATA,
    DATASET_ENV,
    DATASET_MARKER,
    DataConfig,
    cifar10_profile,
    cifar10_smoke_profile,
    dataset_name,
    default_profile,
    get_profile,
    smoke_profile,
)


def _mark(directory, name: str) -> None:
    (directory / DATASET_MARKER).write_text(json.dumps({"dataset": name}), encoding="utf-8")


def test_directory_without_marker_is_mnist(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    assert dataset_name() == "mnist"
    assert get_profile(False) == default_profile()
    assert get_profile(True) == smoke_profile()


def test_mnist_profile_keeps_every_protocol_value() -> None:
    """新加的 `data` 與 `pilot` 兩塊之外，MNIST 的設定一個欄位都不動（v1.3 的紀錄就是用它寫的）。"""
    profile = default_profile()
    assert profile.data == DataConfig()
    assert profile.data.image_shape == (1, 28, 28)
    assert (profile.data.train_size, profile.data.test_size) == (60_000, 10_000)
    assert profile.name == "default"
    assert profile.train.epochs == 40 and profile.train.batch_size == 128
    assert profile.unet.in_channels == profile.unet.out_channels == 1
    assert profile.dit.image_size == 28 and profile.dit.in_channels == 1
    assert profile.ae.in_channels == 1
    assert profile.judge.min_test_accuracy == 0.99 and profile.judge.enforce_min_accuracy is True
    assert profile.evaluation.mem_hist_max == 8.0
    assert profile.gan.budget_updates == 18720 and profile.gan.epochs == 40


def test_marked_directory_is_cifar10(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    _mark(tmp_path, "cifar10")
    assert dataset_name() == "cifar10"
    profile = get_profile(False)
    assert profile == cifar10_profile()
    assert profile.name == "cifar10"
    assert profile.data == CIFAR10_DATA
    assert profile.data.image_shape == (3, 32, 32)
    assert get_profile(True) == cifar10_smoke_profile()
    assert get_profile(True).smoke is True


def test_cifar10_profile_shapes_agree_with_the_dataset() -> None:
    """每一個看影像的網路設定都與資料集的形狀一致：兩邊分岔的話，網路建得起來卻吃錯形狀。"""
    for profile in (cifar10_profile(), cifar10_smoke_profile()):
        channels, size = profile.data.channels, profile.data.image_size
        assert profile.unet.in_channels == profile.unet.out_channels == channels
        assert (profile.dit.in_channels, profile.dit.image_size) == (channels, size)
        assert profile.ae.in_channels == channels


def test_environment_variable_must_match_the_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(DATASET_ENV, "cifar10")
    with pytest.raises(RuntimeError, match=DATASET_ENV):
        dataset_name()
    with pytest.raises(RuntimeError):
        get_profile(False)
    _mark(tmp_path, "cifar10")
    assert dataset_name() == "cifar10"
    monkeypatch.setenv(DATASET_ENV, "mnist")
    with pytest.raises(RuntimeError, match="cifar10"):
        dataset_name()


def test_unknown_dataset_in_the_marker_is_rejected(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    _mark(tmp_path, "svhn")
    with pytest.raises(ValueError, match="svhn"):
        dataset_name()


def test_repository_run_directory_is_marked_cifar10() -> None:
    from conftest import ROOT

    marker = ROOT / "runs" / "cifar10" / DATASET_MARKER
    assert json.loads(marker.read_text(encoding="utf-8")) == {"dataset": "cifar10"}


def test_profile_blocks_are_serialisable() -> None:
    """`metadata.config` 由 `to_plain` 寫出：新的兩塊必須是 dataclass，資料集的名字才會出現在每份紀錄裡。"""
    from genlab.utils import to_plain

    plain = to_plain(cifar10_profile())
    assert plain["data"]["name"] == "cifar10" and plain["data"]["channels"] == 3
    assert plain["pilot"]["tstr_range_pp"] == 2.0 and plain["pilot"]["tstr_range_ceiling_std_multiple"] == 5.0
    assert dataclasses.is_dataclass(config.PilotConfig())
