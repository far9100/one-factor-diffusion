# 效率統計的測試（plan.md §4.7 第 5 項、§5 Phase 2 任務 2）。
"""FLOPs 的計數慣例必須先釘住。

「一次乘加算一個 FLOP 還是兩個」是各家工具不一致的地方，而整張 F3（品質對計算）
的橫軸都建立在這個慣例上。若慣例弄錯，四個軸向的相對位置會整體平移——
圖看起來一樣合理，結論卻換了一個。所以拿 `Linear` 這個手算得出來的例子當基準。
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from genlab.eval.efficiency import (
    count_gflops,
    efficiency_report,
    forward_gflops,
    parameter_count,
)


def test_flop_counter_reports_two_times_in_times_out_for_a_linear() -> None:
    """`Linear(in, out)` 在 batch 1 上是 2·in·out：乘與加各算一次。"""
    in_features, out_features = 64, 32
    layer = nn.Linear(in_features, out_features, bias=False)
    x = torch.zeros(1, in_features)
    gflops = count_gflops(lambda: layer(x))
    assert gflops * 1e9 == pytest.approx(2 * in_features * out_features)


def test_flop_count_scales_with_batch() -> None:
    layer = nn.Linear(16, 8, bias=False)
    one = count_gflops(lambda: layer(torch.zeros(1, 16)))
    ten = count_gflops(lambda: layer(torch.zeros(10, 16)))
    assert ten == pytest.approx(10 * one)


def test_parameter_count_matches_a_hand_computation() -> None:
    layer = nn.Linear(5, 3)  # 5*3 權重 + 3 偏置
    assert parameter_count(layer) == 18


def test_forward_gflops_uses_batch_one() -> None:
    """回傳的必須是「每張影像」的成本，才能直接乘以 NFE。"""

    class _Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(28 * 28, 10, bias=False)

        def forward(self, x, t, y):  # noqa: ANN001
            return self.fc(x.flatten(1))

    gflops = forward_gflops(_Net(), (1, 28, 28))
    assert gflops * 1e9 == pytest.approx(2 * 784 * 10)


def test_efficiency_report_has_every_field_of_the_schema() -> None:
    report = efficiency_report(
        params=12_517_761, gflops_forward=2.824, nfe=100,
        train_seconds=1683.2, gen_seconds=248.0, gen_seconds_per_image=0.0248,
    )
    assert set(report) == {
        "params", "params_ae", "params_decoder", "gflops_forward", "gflops_decoder",
        "nfe", "train_seconds", "ae_train_seconds", "gen_seconds", "gen_seconds_per_image",
    }


def test_axis_c_only_fields_are_none_not_zero() -> None:
    """非軸向 C 的四個欄位必須是 None。

    0 會被讀成「量到了 0」，實際上是「這個軸向沒有自編碼器」——而主表會把兩者
    印成同一個東西。
    """
    report = efficiency_report(
        params=1, gflops_forward=1.0, nfe=1,
        train_seconds=1.0, gen_seconds=1.0, gen_seconds_per_image=1.0,
    )
    for field in ("params_ae", "params_decoder", "gflops_decoder", "ae_train_seconds"):
        assert report[field] is None
