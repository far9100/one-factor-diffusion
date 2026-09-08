# `scripts/evaluate.py` 的取樣器派工測試（plan.md §4.6、§4.8）。
"""這支測的是「哪個格位跑哪個取樣器、用幾步」，不是取樣器本身。

派工錯了幾乎不會有任何徵兆。`euler10` 與 `euler100` 如果都沿用同一個預設步數，
四個格位會各自寫出一份完整、格式正確、數字合理的 JSON——只是它們全是同一個設定，
而 F2 的步數曲線會變成一條水平線，讀起來像是「Euler 對步數不敏感」這個實驗結論。
DDIM 的四格同理。這是這支腳本裡唯一一處「錯了看不出來」的地方，所以獨立釘住。
"""

from __future__ import annotations

import pytest
import torch

from conftest import load_script
from genlab.config import smoke_profile
from genlab.diffusion.schedule import NoiseSchedule
from genlab.matrix import Cell

evaluate = load_script("evaluate")


class _Spy:
    """回 0 的假模型，記下每次被呼叫時的時間輸入。"""

    null_label_index = 10

    def __init__(self) -> None:
        self.calls: list[torch.Tensor] = []

    def __call__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.calls.append(t.detach().clone())
        return torch.zeros_like(x)


def _run(cell: Cell) -> _Spy:
    schedule = NoiseSchedule(smoke_profile().schedule, device="cpu")
    spy = _Spy()
    sampler = evaluate.build_sampler(cell, spy, schedule)
    sampler(
        shape=(2, 1, 28, 28),
        labels=torch.arange(2),
        w=1.0,
        generator=torch.Generator().manual_seed(0),
        device="cpu",
    )
    return spy


@pytest.mark.parametrize("steps", [3, 7, 11])
@pytest.mark.parametrize("sampler", ["ddim", "euler"])
def test_step_count_comes_from_the_cell(sampler: str, steps: int) -> None:
    """四個步數格位必須真的跑不同的步數，而不是共用一個預設值。"""
    spy = _run(Cell("ddpm_unet_pixel" if sampler == "ddim" else "fm_unet_pixel", sampler, steps, 1.0, 0))
    assert len(spy.calls) == steps


def test_euler_and_ddim_walk_time_in_opposite_directions() -> None:
    """兩個取樣器都是確定性的，但時間的方向與型別都不同。

    DDIM 由 T−1 遞減走到 0，時間是整數時間步；Euler 由 0 遞增走到 1（送進嵌入前
    乘 1000），時間是浮點數。派錯的話這兩件事都會反過來，而輸出仍然是合法影像。
    """
    from genlab.diffusion.flow import TIME_SCALE

    ddim = [float(t.reshape(-1)[0]) for t in _run(Cell("ddpm_unet_pixel", "ddim", 5, 1.0, 0)).calls]
    euler = [float(t.reshape(-1)[0]) for t in _run(Cell("fm_unet_pixel", "euler", 5, 1.0, 0)).calls]

    assert ddim == sorted(ddim, reverse=True) and ddim[-1] == 0.0
    assert all(float(t).is_integer() for t in ddim)
    assert euler == pytest.approx([i / 5 * TIME_SCALE for i in range(5)])


def test_ancestral_refuses_a_step_count_that_is_not_T() -> None:
    # 祖先取樣沒有步數可選（§4.6）；接受一個不同的步數會安靜地產生一個沒有意義的格位。
    schedule = NoiseSchedule(smoke_profile().schedule, device="cpu")
    cell = Cell("ddpm_unet_pixel", "ancestral", schedule.num_timesteps - 1, 1.0, 0)
    with pytest.raises(ValueError, match="祖先取樣"):
        evaluate.build_sampler(cell, _Spy(), schedule)


def test_implemented_models_matches_what_train_can_produce() -> None:
    """`evaluate.py` 與 `train.py` 的已實作清單必須一致。

    兩邊各有一份手寫清單，分開來看都是對的；不一致的後果是「訓練得出來卻評估不了」
    或反過來，而那要等到跑到一半才會發現。
    """
    train = load_script("train")
    assert set(evaluate.IMPLEMENTED_MODELS) == set(train.IMPLEMENTED)
