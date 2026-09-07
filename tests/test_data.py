# data.py 的測試：數值範圍與形狀、子集平衡與決定性、uint8 往返。
"""資料層的性質測試。

uint8 往返是這裡最重要的一條：生成集合以 uint8 儲存，再映回 [-1, 1] 餵給指標。
如果這個映射不是無損的（對來自 uint8 的值而言），TSTR 與 FD 量到的就有一部分是
量化誤差而不是模型差異，而且所有 108 個 cell 都會同時中招。

需要真實 MNIST 的測試會在資料不存在時 skip，這樣全新 clone 不必連網也能跑完
（§5 Phase 7 的驗收條件）。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from genlab.data import (
    DEFAULT_ROOT,
    Split,
    from_uint8,
    iter_batches,
    load_split,
    per_class_subset,
    steps_per_epoch,
    to_uint8,
)


def _split_from_fixture(fake) -> Split:
    return Split(images=fake.images, labels=fake.labels)


# --------------------------------------------------------------------------------------
# uint8 往返
# --------------------------------------------------------------------------------------


def test_uint8_round_trip_is_lossless_for_all_256_levels() -> None:
    levels = torch.arange(256, dtype=torch.uint8).reshape(256, 1, 1, 1).expand(256, 1, 28, 28).contiguous()
    recovered = to_uint8(from_uint8(levels))
    assert torch.equal(recovered, levels)


def test_from_uint8_maps_endpoints_exactly() -> None:
    endpoints = torch.tensor([0, 255], dtype=torch.uint8).reshape(2, 1, 1, 1).expand(2, 1, 28, 28).contiguous()
    values = from_uint8(endpoints)
    assert float(values[0].min()) == pytest.approx(-1.0)
    assert float(values[1].max()) == pytest.approx(1.0)


def test_to_uint8_clamps_out_of_range_values() -> None:
    # 取樣器不 clamp（§4.6），所以超出 [-1, 1] 的值一定會走到這裡；量化必須把它們夾住。
    wild = torch.tensor([-4.0, -1.0, 0.0, 1.0, 7.0]).reshape(5, 1, 1, 1).expand(5, 1, 28, 28).contiguous()
    quantised = to_uint8(wild)
    assert int(quantised[0].max()) == 0
    assert int(quantised[4].min()) == 255
    assert int(quantised[2].flatten()[0]) == 128  # 0.0 → round(127.5) = 128


def test_from_uint8_rejects_float_input() -> None:
    with pytest.raises(TypeError):
        from_uint8(torch.zeros(2, 1, 28, 28))


# --------------------------------------------------------------------------------------
# Split 的不變式
# --------------------------------------------------------------------------------------


def test_split_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError):
        Split(images=torch.zeros(4, 3, 28, 28), labels=torch.zeros(4, dtype=torch.int64))
    with pytest.raises(ValueError):
        Split(images=torch.zeros(4, 1, 28, 28), labels=torch.zeros(3, dtype=torch.int64))
    with pytest.raises(ValueError):
        Split(images=torch.zeros(4, 1, 28, 28), labels=torch.zeros(4, dtype=torch.float32))


# --------------------------------------------------------------------------------------
# 類別平衡子集
# --------------------------------------------------------------------------------------


def test_per_class_subset_is_balanced(fake_train) -> None:
    subset = per_class_subset(_split_from_fixture(fake_train), n_per_class=5, seed=0)
    assert len(subset) == 50
    assert subset.class_counts() == [5] * 10


def test_per_class_subset_is_deterministic(fake_train) -> None:
    split = _split_from_fixture(fake_train)
    a = per_class_subset(split, n_per_class=5, seed=123)
    b = per_class_subset(split, n_per_class=5, seed=123)
    assert torch.equal(a.images, b.images)
    assert torch.equal(a.labels, b.labels)


def test_per_class_subset_varies_with_seed(fake_train) -> None:
    split = _split_from_fixture(fake_train)
    a = per_class_subset(split, n_per_class=5, seed=0)
    b = per_class_subset(split, n_per_class=5, seed=1)
    assert not torch.equal(a.labels, b.labels) or not torch.equal(a.images, b.images)


def test_per_class_subset_rejects_impossible_request(fake_train) -> None:
    with pytest.raises(ValueError):
        per_class_subset(_split_from_fixture(fake_train), n_per_class=1000, seed=0)


def test_per_class_subset_does_not_return_sorted_labels(fake_train) -> None:
    # 標籤若成排序好的區塊，任何沒有 shuffle 的下游批次切分都會看到病態的類別排列。
    subset = per_class_subset(_split_from_fixture(fake_train), n_per_class=8, seed=7)
    assert not torch.equal(subset.labels, subset.labels.sort().values)


# --------------------------------------------------------------------------------------
# 批次迭代
# --------------------------------------------------------------------------------------


def test_iter_batches_step_count_matches_budget(fake_train) -> None:
    split = _split_from_fixture(fake_train)
    generator = torch.Generator().manual_seed(0)
    batches = list(iter_batches(split, batch_size=64, generator=generator))
    assert len(batches) == steps_per_epoch(len(split), 64)
    assert all(x.shape[0] == 64 for x, _ in batches)


def test_steps_per_epoch_matches_the_protocol() -> None:
    # §4.5：40 epochs × ⌊60000/128⌋ = 40 × 468 = 18,720 步。
    assert steps_per_epoch(60_000, 128) == 468
    assert 40 * steps_per_epoch(60_000, 128) == 18_720


def test_iter_batches_is_deterministic_for_the_same_seed(fake_train) -> None:
    split = _split_from_fixture(fake_train)
    first = [y.clone() for _, y in iter_batches(split, 32, generator=torch.Generator().manual_seed(5))]
    second = [y.clone() for _, y in iter_batches(split, 32, generator=torch.Generator().manual_seed(5))]
    assert all(torch.equal(a, b) for a, b in zip(first, second))


def test_iter_batches_covers_every_sample_without_repeats(fake_train) -> None:
    split = _split_from_fixture(fake_train)
    generator = torch.Generator().manual_seed(0)
    seen = torch.cat([y for _, y in iter_batches(split, 32, generator=generator)])
    assert seen.numel() == len(split)  # 320 可被 32 整除，drop_last 不會丟掉任何一筆
    assert sorted(seen.tolist()) == sorted(split.labels.tolist())


# --------------------------------------------------------------------------------------
# 真實 MNIST（資料不在就 skip）
# --------------------------------------------------------------------------------------


def _mnist_present() -> bool:
    return (Path(DEFAULT_ROOT) / "MNIST" / "raw" / "train-images-idx3-ubyte").exists()


requires_mnist = pytest.mark.skipif(not _mnist_present(), reason="本機尚未下載 MNIST")


@requires_mnist
@pytest.mark.parametrize(("name", "size"), [("train", 60_000), ("test", 10_000)])
def test_real_split_shape_and_range(name: str, size: int) -> None:
    split = load_split(name, download=False)  # type: ignore[arg-type]
    assert len(split) == size
    assert split.images.shape == (size, 1, 28, 28)
    assert split.images.dtype == torch.float32
    assert split.labels.dtype == torch.int64
    assert float(split.images.min()) == pytest.approx(-1.0)
    assert float(split.images.max()) == pytest.approx(1.0)
    assert set(split.labels.unique().tolist()) == set(range(10))


@requires_mnist
def test_real_test_split_class_counts() -> None:
    # 測試集各類並不等量（892 到 1135）。逐類 PRDC 的參考集大小因此不同，
    # 這件事必須被記錄下來，而不是在某個 cell 突然變成一個謎樣的偏差。
    counts = load_split("test", download=False).class_counts()
    assert counts == [980, 1135, 1032, 1010, 982, 892, 958, 1028, 974, 1009]
    assert sum(counts) == 10_000


@requires_mnist
def test_real_data_survives_the_uint8_round_trip() -> None:
    split = load_split("test", download=False)
    assert torch.equal(from_uint8(to_uint8(split.images)), split.images)
