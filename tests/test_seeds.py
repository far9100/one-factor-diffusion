# 種子推導的測試（plan.md §2.3 第 2 條）。
"""種子必須是確定的、互異的，而且落在三個 RNG 都接受的範圍內。

其中 real_ceiling 那組特別重要：如果三個索引的鍵沒有把索引內插進去，
三次重複會抽到同一個子集與同一個 TSTR 種子，天花板的標準差就恆為 0——
主要指標的參考線失去誤差棒，而且完全沒有錯誤訊息。
"""

from __future__ import annotations

import pytest

from genlab.matrix import (
    ae_scale_seed,
    gen_seed,
    memorization_split_seed,
    real_ceiling_subset_seed,
    real_ceiling_tstr_seed,
    tstr_seed,
)
from genlab.utils import derive_seed


def test_derive_seed_is_deterministic() -> None:
    assert derive_seed("gen|ddpm_unet_pixel|s0") == derive_seed("gen|ddpm_unet_pixel|s0")


def test_derive_seed_distinguishes_distinct_keys() -> None:
    keys = [
        "gen|ddpm_unet_pixel|s0",
        "gen|ddpm_unet_pixel|s1",
        "gen|fm_unet_pixel|s0",
        "tstr|ddpm_unet_pixel-ddim50-w2.0-s0",
        "tstr|ddpm_unet_pixel-ddim50-w2.0-s1",
    ]
    seeds = [derive_seed(k) for k in keys]
    assert len(set(seeds)) == len(keys)


def test_derive_seed_fits_numpy_range() -> None:
    # numpy.random.seed 只接受 0 .. 2**32 - 1；取 sha256 前 8 個十六進位字元剛好落在裡面。
    for key in ["a", "b", "gen|ddpm_dit_pixel|s2", "real_ceiling|subset|2"]:
        seed = derive_seed(key)
        assert 0 <= seed < 2**32


def test_real_ceiling_seeds_differ_across_indices() -> None:
    subset = [real_ceiling_subset_seed(i) for i in (0, 1, 2)]
    tstr = [real_ceiling_tstr_seed(i) for i in (0, 1, 2)]
    assert len(set(subset)) == 3, "三個天花板重複抽到同一個子集，標準差會恆為 0"
    assert len(set(tstr)) == 3, "三個天花板重複用同一個 TSTR 種子，標準差會恆為 0"
    assert not set(subset) & set(tstr), "子集種子與 TSTR 種子不該相撞"


def test_gen_seed_ignores_steps_and_w() -> None:
    # 這正是配對比較的來源：同一個訓練網路的所有 steps 與 w 格位共用同一批初始雜訊。
    assert gen_seed("ddpm_unet_pixel", 0) == gen_seed("ddpm_unet_pixel", 0)
    assert gen_seed("ddpm_unet_pixel", 0) != gen_seed("ddpm_unet_pixel", 1)
    assert gen_seed("ddpm_unet_pixel", 0) != gen_seed("fm_unet_pixel", 0)


def test_tstr_seed_varies_per_cell() -> None:
    a = tstr_seed("ddpm_unet_pixel-ddim50-w2.0-s0")
    b = tstr_seed("ddpm_unet_pixel-ddim50-w3.0-s0")
    assert a != b


def test_other_named_seeds_are_distinct() -> None:
    seeds = {
        ae_scale_seed(0),
        ae_scale_seed(1),
        memorization_split_seed(),
        gen_seed("ddpm_unet_latent", 0),
    }
    assert len(seeds) == 4


@pytest.mark.parametrize("index", [0, 1, 2])
def test_real_ceiling_seed_is_stable(index: int) -> None:
    assert real_ceiling_subset_seed(index) == real_ceiling_subset_seed(index)
