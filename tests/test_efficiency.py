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
    count_training_gflops,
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


def test_training_count_includes_the_backward_pass() -> None:
    """一層 `Linear` 的一步：前向 2·B·in·out，反向只算權重的梯度（輸入不要梯度）再 2·B·in·out，合計前向的 2 倍。

    疊兩層時第二層還要算輸入的梯度，梯度才傳得回第一層：再多 2·B·h·out。AdamW 與梯度裁剪是逐元素運算，不在計數裡——
    Phase 10 的訓練 FLOPs 就是這樣包住整個訓練步數的。
    """
    batch, in_features, hidden, out_features = 4, 16, 8, 3
    x = torch.zeros(batch, in_features)
    layer = nn.Linear(in_features, out_features, bias=False)
    one = count_training_gflops(lambda: layer(x).sum().backward())
    assert one * 1e9 == pytest.approx(2 * (2 * batch * in_features * out_features))

    first = nn.Linear(in_features, hidden, bias=False)
    second = nn.Linear(hidden, out_features, bias=False)
    parameters = [*first.parameters(), *second.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=1e-3)

    def step() -> None:
        optimizer.zero_grad(set_to_none=True)
        second(first(x)).sum().backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()

    forward = 2 * batch * (in_features * hidden + hidden * out_features)
    assert count_training_gflops(step) * 1e9 == pytest.approx(2 * forward + 2 * batch * hidden * out_features)


def test_training_count_of_a_forward_alone_equals_the_forward_count() -> None:
    layer = nn.Linear(16, 8, bias=False)
    x = torch.zeros(2, 16)
    assert count_training_gflops(lambda: layer(x)) == pytest.approx(count_gflops(lambda: layer(x)))


def test_training_count_survives_a_gradient_penalty_on_a_leaf() -> None:
    """R1 對真實影像（葉節點）取梯度：`FlopCounterMode` 的模組追蹤器在這裡會丟 RuntimeError（torch 2.11），計數必須照樣算得出來。

    一層 `Linear` 的懲罰項：前向 2·B·in·out、對輸入的梯度 2·B·out·in、懲罰項對權重的反向 2·B·out·in，合計 3 倍。
    """
    batch, in_features, out_features = 4, 16, 3
    layer = nn.Linear(in_features, out_features, bias=False)

    def penalty() -> None:
        x = torch.zeros(batch, in_features, requires_grad=True)
        (grad,) = torch.autograd.grad(layer(x).sum(), x, create_graph=True)
        grad.pow(2).sum().backward()

    assert count_training_gflops(penalty) * 1e9 == pytest.approx(3 * (2 * batch * in_features * out_features))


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
