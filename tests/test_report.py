# cell JSON 的組裝與 valid 旗標（plan.md §4.8、§5 Phase 2 任務 1）。
"""§4.8 的 schema 是一份契約：五個軸向、108 個格位都必須產出同樣的鍵。

契約若在某個軸向漏了一欄，`aggregate.py` 那一欄就會變成空白，而表格看起來仍然完整。
所以這裡直接比對 `CELL_KEYS`——與 `test_utils.py` 對 `METADATA_KEYS` 的做法一致。
"""

from __future__ import annotations

import pytest

from genlab.eval.report import CELL_KEYS, build_cell_report
from genlab.matrix import Cell


def _blocks(nonfinite: int = 0) -> dict:
    return {
        "generation": {
            "generation_seconds": 1.0,
            "generation_seconds_per_image": 1e-4,
            "generation_batch": 250,
            "clip_fraction": 0.01,
            "max_abs": 1.03,
            "nonfinite_count": nonfinite,
            "peak_vram_bytes": None,
        },
        "tstr_block": {"accuracy": 0.9, "per_class": [0.9] * 10, "confusion": [[0] * 10] * 10,
                       "train_accuracy": 1.0},
        "trts_block": {"accuracy": 0.99, "per_class": [0.99] * 10,
                       "confusion": [[0] * 10] * 10, "errors": []},
        "features": {"fd": 1.0, "prdc": {"precision": 1.0, "recall": 1.0, "density": 1.2,
                                         "coverage": 1.0, "k": 5, "per_class": {}}},
        "memorization": {"tau": 1.28, "mem_rate": 0.01, "min_dist": 0.5,
                         "median_dist": 4.0, "hist": [0] * 64},
        "efficiency": {"params": 1, "gflops_forward": 1.0, "nfe": 100},
        "metadata": {"git_commit": "abc"},
    }


def test_report_has_exactly_the_keys_of_section_4_8() -> None:
    cell = Cell("ddpm_unet_pixel", "ddim", 50, 2.0, 0)
    report = build_cell_report(cell, **_blocks())
    assert set(report) == set(CELL_KEYS)


def test_report_carries_the_cell_identity() -> None:
    cell = Cell("ddpm_unet_pixel", "ddim", 50, 2.0, 0)
    report = build_cell_report(cell, **_blocks())
    assert report["cell_id"] == "ddpm_unet_pixel-ddim50-w2.0-s0"
    assert report["axis"] == "A"
    assert (report["sampler"], report["steps"], report["w"], report["train_seed"]) == ("ddim", 50, 2.0, 0)


def test_a_finite_generation_is_valid() -> None:
    cell = Cell("ddpm_unet_pixel", "ancestral", 1000, 2.0, 0)
    assert build_cell_report(cell, **_blocks(nonfinite=0))["valid"] is True


def test_an_injected_nan_makes_the_cell_invalid() -> None:
    """發散的格位必須被標記，而不是以「比較低的分數」混進表格。

    §4.8：`valid` 為 false 的格位保留自己的 JSON 與數字，但 `aggregate.py` 會把它
    排除在每一張表與每一張圖之外。沒有這個旗標，一個生成了 NaN 的設定看起來
    只會像是「那個設定比較差」。
    """
    cell = Cell("ddpm_unet_pixel", "ancestral", 1000, 2.0, 0)
    report = build_cell_report(cell, **_blocks(nonfinite=1))
    assert report["valid"] is False
    # 指標本身仍然保留：它們是事實，只是不該進表格。
    assert report["tstr"]["accuracy"] == 0.9


@pytest.mark.parametrize("count", [1, 7, 10_000])
def test_any_nonfinite_value_invalidates_the_cell(count: int) -> None:
    cell = Cell("ddpm_unet_pixel", "ddim", 50, 2.0, 0)
    assert build_cell_report(cell, **_blocks(nonfinite=count))["valid"] is False


def test_end_timestamp_is_stamped_when_the_report_is_assembled() -> None:
    """`end_timestamp` 必須是評估結束的時刻，不是 metadata 區塊建好的時刻。

    Phase 6 的 108 格把每格約 40 秒的評估記成 0 秒（`-72`）：`metadata_block` 在
    `evaluate_generated_set` 的引數裡就建好了，時間戳落在評估之前。報告組裝時重蓋一次：
    傳進來的值（這裡是一個 1970 年的哨兵）必須被換掉，而且不能改到呼叫端的字典。
    """
    from genlab.utils import utc_timestamp

    cell = Cell("ddpm_unet_pixel", "ddim", 50, 2.0, 0)
    blocks = _blocks()
    sentinel = "1970-01-01T00:00:00+00:00"
    blocks["metadata"] = {"git_commit": "abc", "end_timestamp": sentinel}
    before = utc_timestamp()
    report = build_cell_report(cell, **blocks)
    stamped = report["metadata"]["end_timestamp"]
    assert stamped != sentinel
    # 同一個固定寬度的 ISO 格式，字串比較就是時間比較。
    assert stamped >= before
    assert blocks["metadata"]["end_timestamp"] == sentinel
