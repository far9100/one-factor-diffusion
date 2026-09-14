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
# --------------------------------------------------------------------------------------
# 冒煙模式的隔離
# --------------------------------------------------------------------------------------


def test_smoke_generated_sets_live_in_their_own_directory() -> None:
    """冒煙的生成集合不能與正式的共用一個目錄。

    冒煙 profile 的 `step_grid` 是 (10,)，所以它產生的 cell id 正好是
    `ddpm_unet_pixel-ddim10-w2.0-s0` 與 `fm_unet_pixel-euler10-w2.0-s0`——
    兩個都是**真實的矩陣格位**。共用目錄的話，隨手一次 `--smoke` 會把 10,000 張正式影像
    換成 100 張，而且不會有任何錯誤訊息：結果 JSON 受保護（smoke 不寫），表格仍然正確，
    只有 V1／V2／V12 會安靜地改用那 100 張。`-09` 為 checkpoint 修過同一個陷阱。
    """
    from genlab.generate import GENERATED_DIR, generated_paths

    real = evaluate.generated_root(False)
    smoke = evaluate.generated_root(True)
    assert real == GENERATED_DIR
    assert smoke != real
    assert GENERATED_DIR in smoke.parents

    # 同一個 cell id 在兩個模式下必須落到不同的檔案。
    at_risk = "ddpm_unet_pixel-ddim10-w2.0-s0"
    assert generated_paths(at_risk, root=real)[0] != generated_paths(at_risk, root=smoke)[0]


@pytest.mark.parametrize("smoke", [False, True])
def test_ancestral_steps_equals_the_schedule_length(smoke: bool) -> None:
    """§4.6：祖先取樣走完全部 T 步，所以兩個常數必須相等。

    冒煙 profile 原本是 10 對 50，於是 `build_sampler` 對任何祖先取樣的格位都直接拒絕，
    `evaluate.py --smoke` 因此跑不了五個主設定裡的三個。從 Phase 2 起就是壞的，
    沒有測試抓到——冒煙測試直接呼叫 `ancestral_sample`，繞過了那個檢查。
    """
    from genlab.config import get_profile

    profile = get_profile(smoke)
    assert profile.evaluation.ancestral_steps == profile.schedule.num_timesteps


# --------------------------------------------------------------------------------------
# 一次前向的取樣器（Phase 8）
# --------------------------------------------------------------------------------------


class _DecoderSpy:
    """只有 `decode` 的假 VAE：記下每次被呼叫的 z 批次，回 λ = 0.5 的影像。"""

    def __init__(self) -> None:
        self.batches: list[int] = []

    def decode(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        self.batches.append(int(z.shape[0]))
        return torch.full((z.shape[0], 1, 28, 28), 0.5)


def test_one_shot_sampler_calls_the_network_once_per_batch(tmp_path, monkeypatch) -> None:
    """`prior` 格位的 NFE 是 1：整條 `ensure_generated` 路徑對每個生成批次只解碼一次。

    多呼叫一次不會出錯——解碼器是確定性的，兩次的輸出一樣——但 `generation_seconds`
    會被算成兩倍，效率欄就系統性地偏了。
    """
    import genlab.generate as generate_module
    from genlab import registry
    from genlab.matrix import Cell

    profile = smoke_profile()
    monkeypatch.setattr(generate_module, "GENERATED_DIR", tmp_path)
    spy = _DecoderSpy()
    loaded = registry.LoadedModel(registry.spec("cvae_bern_pixel"), profile, spy, None)
    cell = Cell.of("cvae_bern_pixel", "prior", 1, "tau", 0.7, 0)

    split, generation, fit = evaluate.ensure_generated(cell, loaded, None, profile, "cpu", None)

    total = profile.evaluation.images_per_class * 10
    batch = profile.evaluation.generation_batch
    assert spy.batches == [batch] * (total // batch)
    assert len(split) == total and fit is None
    # λ = 0.5 經 unit_to_signed 是 0，不會被截斷
    assert generation["clip_fraction"] == 0.0
    # sidecar 記旋鈕與條件性；第二次呼叫沿用既有集合，不再解碼
    from genlab.generate import generated_paths
    from genlab.utils import read_json

    # 冒煙 profile 的生成集合落在 `generated/smoke/`（`-61`），所以 root 是 generated_root(True)
    sidecar = read_json(generated_paths(cell.cell_id, root=evaluate.generated_root(profile.smoke))[1])
    assert sidecar["knob"] == {"name": "tau", "value": 0.7, "text": "tau0.7"}
    assert sidecar["paired_across_knob"] is True and sidecar["fit"] is None
    assert sidecar["conditional"] is True
    before = list(spy.batches)
    evaluate.ensure_generated(cell, loaded, None, profile, "cpu", None)
    assert spy.batches == before
