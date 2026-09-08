# 測試共用的 fixture。核心目的：單元測試永遠不下載資料。
"""合成的 MNIST 樣資料。

為什麼不用真的 MNIST：單元測試要能在沒有網路、沒有 `data/` 的全新 clone 上跑完
（`data/` 被 gitignore，而 §5 Phase 7 的驗收就是「全新 clone 通過 pytest」）。
下載一旦進了測試路徑，測試就會因為鏡像站故障而變紅，跟程式對錯無關。

這份 fixture 只保證形狀、數值範圍、類別平衡與決定性和真資料一致——
這些正是被測程式碼會依賴的性質。
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_script(name: str):
    """把 `scripts/` 下的腳本當模組載入。

    那些腳本不是 `genlab` 套件的一部分（§3.2 把它們放在 `scripts/`），沒有這個
    helper 就無法在測試裡碰到它們——而 `build_sampler` 那類「派給哪個取樣器」的
    邏輯只存在於腳本裡，正是最需要被釘住的地方。
    """
    sys.path.insert(0, str(ROOT / "src"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pytest_configure(config) -> None:  # noqa: ANN001
    """讓測試輸出用 UTF-8。

    Windows 上 Python 3.12 的 stdout 跟隨 cp950，失敗訊息裡的中文 docstring
    與斷言訊息會變亂碼，等於在最需要看懂訊息的時候看不懂。
    """
    import sys

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


@dataclass(frozen=True)
class FakeMNIST:
    """形狀與 §4.1 相同的合成資料集：影像 (N, 1, 28, 28) 落在 [-1, 1]，標籤 int64。"""

    images: "object"  # torch.Tensor，這裡不在模組層 import torch
    labels: "object"

    def __len__(self) -> int:
        return int(self.images.shape[0])


# 類別模板固定用這個種子，與 split 無關。
# 訓練與測試 split 必須共享同一組模板，只有雜訊不同——就像真實 MNIST 的兩個 split
# 是同一批數字的不同樣本。若各自生成模板，兩個 split 的「類別」其實是無關的東西，
# 任何在訓練 split 上學到的模型都無法泛化到測試 split，
# 而那看起來會像「訓練配方壞掉」而不是「fixture 設計錯了」。
_TEMPLATE_SEED = 20260907


def _make_split(n_per_class: int, seed: int) -> FakeMNIST:
    import torch

    num_classes = 10
    labels = torch.arange(num_classes, dtype=torch.int64).repeat_interleave(n_per_class)

    # 讓每個類別有各自的樣貌，否則以類別為條件的測試（TSTR、TRTS、逐類 PRDC）
    # 就算實作把標籤接錯也分不出來。這裡用「每類一個固定的隨機模板加上雜訊」，
    # 是能造出可分辨類別的最簡構造。
    template_generator = torch.Generator().manual_seed(_TEMPLATE_SEED)
    templates = torch.randn(num_classes, 1, 28, 28, generator=template_generator)

    noise_generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(labels.shape[0], 1, 28, 28, generator=noise_generator)
    images = (templates[labels] + 0.3 * noise).clamp(-1.0, 1.0)
    return FakeMNIST(images=images, labels=labels)


@pytest.fixture(scope="session")
def fake_train() -> FakeMNIST:
    """合成的訓練 split：每類 32 張，共 320 張。"""
    return _make_split(n_per_class=32, seed=0)


@pytest.fixture(scope="session")
def fake_test() -> FakeMNIST:
    """合成的測試 split：每類 16 張，共 160 張。與訓練 split 用不同種子。"""
    return _make_split(n_per_class=16, seed=1)
