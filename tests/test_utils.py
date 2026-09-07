# metadata 區塊、JSON 讀寫與設定的測試。
"""metadata 是 §2.3 第 1 條的執行機制：無法追溯到參數的數字不是結果。

所以這裡直接比對 §4.8 列出的鍵——少一個鍵就代表某個 cell 的結果失去了一段出處。
"""

from __future__ import annotations

import pytest

from genlab.config import ScheduleConfig, default_profile, get_profile, smoke_profile
from genlab.utils import METADATA_KEYS, SEED_KEYS, metadata_block, read_json, utc_timestamp, write_json


def test_metadata_block_has_every_key_of_section_4_8() -> None:
    meta = metadata_block(start_timestamp=utc_timestamp(), config=default_profile())
    assert set(meta) == set(METADATA_KEYS)
    assert set(meta["seeds"]) == set(SEED_KEYS)


def test_metadata_block_serialises_the_config() -> None:
    meta = metadata_block(start_timestamp=utc_timestamp(), config=default_profile())
    cfg = meta["config"]
    assert cfg["schedule"]["num_timesteps"] == 1000
    assert cfg["train"]["epochs"] == 40
    assert cfg["evaluation"]["w_main"] == 2.0
    # tuple 必須降成 list，否則 json.dumps 之後再讀回來型別會不一致
    assert isinstance(cfg["unet"]["channel_mults"], list)


def test_metadata_block_rejects_unknown_seed_fields() -> None:
    with pytest.raises(ValueError):
        metadata_block(start_timestamp=utc_timestamp(), config=default_profile(), seeds={"bogus": 1})


def test_write_json_refuses_to_overwrite(tmp_path) -> None:
    path = tmp_path / "cell.json"
    write_json(path, {"a": 1})
    assert read_json(path) == {"a": 1}
    # §2.4 第 3 條：重算前必須在一個說明理由的 commit 裡先刪掉舊檔。
    with pytest.raises(FileExistsError):
        write_json(path, {"a": 2})
    write_json(path, {"a": 2}, overwrite=True)
    assert read_json(path) == {"a": 2}


def test_schedule_endpoints_scale_with_t() -> None:
    """T 偏離 1000 時端點必須等比縮放，否則前向過程到不了雜訊。"""
    protocol = ScheduleConfig()
    assert (protocol.num_timesteps, protocol.beta_start, protocol.beta_end) == (1000, 1e-4, 0.02)

    smoke = ScheduleConfig.for_timesteps(50)
    assert smoke.beta_start == pytest.approx(2e-3)
    assert smoke.beta_end == pytest.approx(0.4)

    # 兩者的 Σβ 應該一致，這才是「等比縮放」真正要保住的量。
    def total_beta(cfg: ScheduleConfig) -> float:
        n = cfg.num_timesteps
        return n * (cfg.beta_start + cfg.beta_end) / 2.0

    assert total_beta(smoke) == pytest.approx(total_beta(protocol))


def test_smoke_profile_is_actually_small_but_not_degenerate() -> None:
    smoke = smoke_profile()
    assert smoke.smoke is True
    assert smoke.train.epochs == 1
    assert smoke.train.train_images == 512
    assert smoke.evaluation.images_per_class == 10
    assert smoke.unet.base_channels == 16
    assert smoke.dit.depth == 2

    # 512 張、batch 128 只有 4 個 optimiser step；0.999**4 = 0.996 會讓取樣用的
    # EMA 權重有 99.6% 還是初始值，等於在測一個隨機網路。
    steps = smoke.train.train_images // smoke.train.batch_size
    assert smoke.train.ema_decay**steps < 0.8

    # judge 是 evaluate 的前提，不能省；但 2 個 epoch 打不到 99%，所以門檻要關掉，
    # 否則 §3.4 的「任何斷言失敗就非零退出」會讓 smoke 必定失敗。
    assert smoke.judge.enforce_min_accuracy is False
    assert default_profile().judge.enforce_min_accuracy is True


def test_get_profile_dispatches() -> None:
    assert get_profile(False).name == "default"
    assert get_profile(True).name == "smoke"


def test_classifier_pools_only_twice() -> None:
    """三次 pool 會得到 3×3，再 adaptive pool 到 4×4 就是上採樣，不增加任何資訊。"""
    cfg = default_profile().classifier
    assert sum(cfg.pool_after) == 2
    assert cfg.channels[-1] * cfg.adaptive_size**2 == 2048


def test_fixture_shapes(fake_train, fake_test) -> None:
    import torch

    assert fake_train.images.shape == (320, 1, 28, 28)
    assert fake_test.images.shape == (160, 1, 28, 28)
    assert fake_train.images.dtype == torch.float32
    assert fake_train.labels.dtype == torch.int64
    assert float(fake_train.images.min()) >= -1.0
    assert float(fake_train.images.max()) <= 1.0
    assert torch.bincount(fake_train.labels, minlength=10).tolist() == [32] * 10
