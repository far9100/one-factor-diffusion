# cell JSON 的組裝與 valid 旗標（plan.md §4.8、§5 Phase 2 任務 1）。
"""§4.8 的 schema 是一份契約：每個家族、兩個矩陣的每一格都必須產出同樣的鍵。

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
    # 擴散格位的旋鈕就是 w，兩個欄位一致
    assert (report["knob"], report["knob_value"]) == ("w", 2.0)


def test_report_carries_the_knob_of_a_phase8_cell() -> None:
    """Phase 8 的格位：`w` 是 null，旋鈕名與值在 `knob`／`knob_value`（§4.8）。"""
    cell = Cell.of("cvae_bern_pixel", "prior", 1, "tau", 1.0, 0)
    report = build_cell_report(cell, **_blocks())
    assert report["cell_id"] == "cvae_bern_pixel-prior1-tau1.0-s0"
    assert report["axis"] == "E"
    assert report["w"] is None
    assert (report["knob"], report["knob_value"]) == ("tau", 1.0)
    assert set(report) == set(CELL_KEYS)


def test_infinite_knob_value_is_stored_as_null() -> None:
    """JSON 沒有無限大：ψ = ∞ 的格位 `knob_value` 寫 null，值由 `cell_id` 還原。"""
    import math

    from genlab.matrix import cell_knob

    cell = Cell.of("cgan_sn_pixel", "direct", 1, "psi", math.inf, 2)
    report = build_cell_report(cell, **_blocks())
    assert report["cell_id"].endswith("-psiinf-s2")
    assert report["knob"] == "psi" and report["knob_value"] is None
    assert cell_knob(report) == ("psi", math.inf)


def test_unconditional_report_keeps_the_keys_with_null_blocks() -> None:
    """無條件格位的 `tstr`／`trts` 是 null，鍵集不變（§4.7 第 3 項）。"""
    cell = Cell.of("ae_prior_latent", "prior", 1, "tau", 1.0, 0)
    blocks = _blocks()
    blocks["tstr_block"] = None
    blocks["trts_block"] = None
    report = build_cell_report(cell, **blocks)
    assert set(report) == set(CELL_KEYS)
    assert report["tstr"] is None and report["trts"] is None
    assert report["axis"] == "C-link" and report["valid"] is True


def test_unconditional_evaluation_uses_judge_labels_for_prdc(fake_train, fake_test) -> None:
    """`conditional=False` 的完整路徑：跳過 TSTR／TRTS，逐類 PRDC 用 judge 的預測分類。

    judge 用一個未訓練的分類器就夠：這裡測的是路徑與記錄，不是數字。
    """
    import torch

    from genlab.config import ClassifierConfig, smoke_profile
    from genlab.data import Split
    from genlab.eval.report import evaluate_generated_set
    from genlab.nn.classifier import Classifier

    torch.manual_seed(0)
    judge = Classifier(ClassifierConfig()).eval()
    generated = Split(images=fake_test.images[:80], labels=torch.arange(10).repeat_interleave(8))
    cell = Cell.of("ae_prior_latent", "prior", 1, "tau", 1.0, 0)
    report = evaluate_generated_set(
        cell,
        generated,
        generation=_blocks()["generation"],
        judge=judge,
        real_train=fake_train,
        real_test=fake_test,
        profile=smoke_profile(),
        efficiency={"params": 1, "gflops_forward": 1.0, "nfe": 1},
        metadata={},
        conditional=False,
    )
    assert set(report) == set(CELL_KEYS)
    assert report["tstr"] is None and report["trts"] is None
    prdc = report["features"]["prdc"]
    assert prdc["labels_source"] == "judge"
    assert len(prdc["per_class"]["coverage"]) == 10
    # 主旋鈕值、種子 0：nearest 要記 16 筆，與條件格位相同
    assert len(report["memorization"]["nearest"]) == 16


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
