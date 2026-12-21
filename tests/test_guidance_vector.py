# Phase 18 的 C：引導向量的診斷（plan.md §4.7 第 10 項 (c)、§4.8）。
"""這支測試守三件事。

**包裝不會被引導兩次。** `GuidanceTransplant` 回傳的已經是引導後的預測；`generate_set` 卻會把集合的 w 交給取樣器。
照 Phase 17 的寫法把 w 轉傳下去，得到的不是例外，而是一組看起來正常、其實被引導了兩次的影像。所以包裝看到 null 標籤的列就報錯，
取樣器收到與包裝不同的 w 也報錯，而「同一個網路的移植」與「整段都開的時間窗」要逐位元等於那個網路自己的取樣。

**量尺讀的是位置，不是 FD 的大小。** 集合之間的 FD 是平方距離：軸正中間的集合到兩端都是四分之一。
規劃這一期時我把它當線性距離讀，對作者說錯了一件事（CHANGELOG 2026-10-06-12）；這裡把那個讀法會出錯的例子釘成已知答案。

**判讀與分解都有已知答案。** φ、ψ、有效性、歸因在界線上的行為寫死；仿射投影在合成的向量上還原已知的權重與包外分量；
表上的數字由合成的紀錄算出來，逐項對得上。
"""

from __future__ import annotations

import csv
import math

import pytest
import torch

from conftest import load_script
from genlab.config import get_profile
from genlab.diffusion.cfg import BranchSwap, GuidanceTransplant, guided_prediction
from genlab.diffusion.ddim import ddim_sample, ddim_timesteps
from genlab.diffusion.schedule import NoiseSchedule
from genlab.eval import guidance_branches as gb
from genlab.eval import guidance_vector as gv
from genlab.eval.feature_metrics import frechet_distance
from genlab.matrix import TRAIN_SEEDS, gen_seed
from genlab.utils import write_json
from test_dit_guidance import _tiny_networks, _write_guidance_inputs
from test_phase16_grids import primary_dir  # noqa: F401  (fixture)


class _Linear:
    """假模型：輸出 = gain·x + 標籤決定的偏移 + bias；null 標籤的偏移另給。記下每次呼叫看到的列數。

    條件預測減無條件預測 = slope·(y + 1) − null，與 x 和 bias 都無關：引導向量有封閉解。
    """

    null_label_index = 10

    def __init__(self, gain: float, slope: float, null: float, bias: float = 0.0) -> None:
        self.gain, self.slope, self.null, self.bias = gain, slope, null, bias
        self.rows: list[int] = []

    def __call__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.rows.append(int(x.shape[0]))
        labelled = self.slope * (y.to(x.dtype) + 1.0)
        offset = torch.where(y == self.null_label_index, torch.full_like(labelled, self.null), labelled)
        return self.gain * x + offset.view(-1, *[1] * (x.ndim - 1)) + self.bias


class _Counting:
    """包住一個網路，數它看到幾列。"""

    def __init__(self, network) -> None:  # noqa: ANN001
        self.network = network
        self.null_label_index = network.null_label_index
        self.rows = 0

    def __call__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.rows += int(x.shape[0])
        return self.network(x, t, y)


def _batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.arange(4 * 1 * 2 * 2, dtype=torch.float32).reshape(4, 1, 2, 2) / 10.0
    return x, torch.full((4,), 7, dtype=torch.int64), torch.tensor([0, 1, 2, 3])


# --------------------------------------------------------------------------------------
# 包裝
# --------------------------------------------------------------------------------------


def test_the_wrapper_adds_the_guide_networks_own_guidance_vector() -> None:
    """base(x, y) + (w − 1)·(guide(x, y) − guide(x, ∅))；w = 1 時只有條件預測，引導的網路一次都不會被呼叫。"""
    base, guide = _Linear(2.0, 1.0, 0.5), _Linear(3.0, 10.0, 4.0)
    x, t, y = _batch()
    out = GuidanceTransplant(base, guide, 3.0)(x, t, y)
    vector = (10.0 * (y.float() + 1.0) - 4.0).view(-1, 1, 1, 1)
    assert torch.allclose(out, 2.0 * x + (y.float() + 1.0).view(-1, 1, 1, 1) + 2.0 * vector)
    # 條件的網路看到一批，引導的網路看到條件與無條件串在一起的兩批
    assert base.rows == [4] and guide.rows == [8]

    base, guide = _Linear(2.0, 1.0, 0.5), _Linear(3.0, 10.0, 4.0)
    assert torch.equal(GuidanceTransplant(base, guide, 1.0)(x, t, y), _Linear(2.0, 1.0, 0.5)(x, t, y))
    assert guide.rows == []


def test_one_network_on_both_sides_is_its_own_guided_prediction() -> None:
    """同一個網路的移植逐位元等於 `guided_prediction`，而且只做一次串接的前向。"""
    unet, dit, profile = _tiny_networks()
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(6, *profile.data.image_shape, generator=generator)
    t = torch.full((6,), 17, dtype=torch.int64)
    y = torch.arange(6)
    for network in (unet, dit):
        with torch.no_grad():
            expected = guided_prediction(network, x, t, y, 2.5)
            assert torch.equal(GuidanceTransplant(network, network, 2.5)(x, t, y), expected)
            # 取樣器呼叫包裝的方式：w = 1 的 `guided_prediction`
            assert torch.equal(guided_prediction(GuidanceTransplant(network, network, 2.5), x, t, y, 1.0), expected)
    counted = _Counting(unet)
    with torch.no_grad():
        GuidanceTransplant(counted, counted, 2.5)(x, t, y)
    assert counted.rows == 12


def test_a_tensor_common_to_both_guide_branches_cancels() -> None:
    """引導網路的兩個分支加上同一個張量，移植的輸出不變；分支交換沒有這個性質——這正是兩者的差別。"""
    x, t, y = _batch()
    base = _Linear(2.0, 1.0, 0.5)
    plain = GuidanceTransplant(base, _Linear(3.0, 10.0, 4.0), 3.0)(x, t, y)
    shifted = GuidanceTransplant(base, _Linear(3.0, 10.0, 4.0, bias=5.0), 3.0)(x, t, y)
    assert torch.allclose(plain, shifted)
    swap_plain = guided_prediction(BranchSwap(base, _Linear(3.0, 10.0, 4.0)), x, t, y, 3.0)
    swap_shifted = guided_prediction(BranchSwap(base, _Linear(3.0, 10.0, 4.0, bias=5.0)), x, t, y, 3.0)
    # 交換：guided = uncond + w·(cond − uncond)，無條件那一邊多出來的 5 留在裡面，乘上 (1 − w)
    assert torch.allclose(swap_shifted - swap_plain, torch.full_like(x, (1.0 - 3.0) * 5.0))


def test_a_second_application_of_guidance_is_refused() -> None:
    """包裝拿到 null 標籤的列就是有人又套了一次引導；取樣器收到與包裝不同的 w 也一樣。兩者都報錯，不安靜地算下去。"""
    x, t, y = _batch()
    wrapper = GuidanceTransplant(_Linear(2.0, 1.0, 0.5), _Linear(3.0, 10.0, 4.0), 2.0)
    with pytest.raises(ValueError, match="引導了兩次"):
        guided_prediction(wrapper, x, t, y, 2.0)
    with pytest.raises(ValueError, match="null"):
        wrapper(x, t, torch.tensor([0, 1, 10, 3]))
    with pytest.raises(ValueError, match="null token"):
        GuidanceTransplant(_Linear(1.0, 1.0, 0.0), type("Other", (), {"null_label_index": 11})(), 2.0)

    script = load_script("dit_guidance")
    unet, _, profile = _tiny_networks()
    schedule = NoiseSchedule(profile.schedule, device="cpu")
    sampler = script.guided_sampler(unet, unet, schedule, 5, 2.0)
    labels = torch.arange(4)
    with pytest.raises(ValueError, match="w = 2"):
        sampler(shape=(4, *profile.data.image_shape), labels=labels, w=3.0, generator=torch.Generator().manual_seed(0), device="cpu")
    with pytest.raises(ValueError, match="引導了兩次"):
        ddim_sample(GuidanceTransplant(unet, unet, 2.0), schedule, (4, *profile.data.image_shape), labels, steps=5, w=2.0,
                    generator=torch.Generator().manual_seed(0), device="cpu")


def test_the_window_depends_on_the_timestep_only() -> None:
    """窗外只有條件預測；判斷只看時間步，所以呼叫的次數與順序不影響結果。一批裡時間步不一致就報錯。"""
    base, guide = _Linear(2.0, 1.0, 0.5), _Linear(3.0, 10.0, 4.0)
    x, _, y = _batch()
    wrapper = GuidanceTransplant(base, guide, 3.0, active=lambda step: step >= 5)
    inside, outside = torch.full((4,), 7, dtype=torch.int64), torch.full((4,), 3, dtype=torch.int64)
    plain = _Linear(2.0, 1.0, 0.5)(x, outside, y)
    guided = GuidanceTransplant(_Linear(2.0, 1.0, 0.5), _Linear(3.0, 10.0, 4.0), 3.0)(x, inside, y)
    for t, expected in ((outside, plain), (outside, plain), (inside, guided), (outside, plain), (inside, guided)):
        assert torch.allclose(wrapper(x, t, y), expected)
    assert guide.rows == [8, 8]
    with pytest.raises(ValueError, match="同一個時間步"):
        wrapper(x, torch.tensor([7, 7, 3, 3]), y)


def test_sampling_through_the_wrapper_reproduces_the_pure_sampler() -> None:
    """`--check` 檢的三件事：同一個網路的移植、整段都開的時間窗等於它自己引導後的取樣；整段都關的等於 w = 1 的取樣。"""
    script = load_script("dit_guidance")
    unet, dit, profile = _tiny_networks()
    schedule = NoiseSchedule(profile.schedule, device="cpu")
    shape, labels, steps = (5, *profile.data.image_shape), torch.arange(5), 10
    sequence = list(ddim_timesteps(schedule.num_timesteps, steps))

    def sample(sampler, w: float) -> torch.Tensor:  # noqa: ANN001
        return sampler(shape=shape, labels=labels, w=w, generator=torch.Generator().manual_seed(11), device="cpu")

    def pure(network, w: float) -> torch.Tensor:  # noqa: ANN001
        return ddim_sample(network, schedule, shape, labels, steps=steps, w=w, generator=torch.Generator().manual_seed(11), device="cpu")

    everything, nothing = frozenset(sequence), frozenset()
    for network in (unet, dit):
        guided, plain = pure(network, 2.0), pure(network, 1.0)
        assert not torch.equal(guided, plain)
        assert torch.equal(sample(script.guided_sampler(network, network, schedule, steps, 2.0), 2.0), guided)
        assert torch.equal(sample(script.guided_sampler(network, network, schedule, steps, 2.0, lambda s: int(s) in everything), 2.0), guided)
        assert torch.equal(sample(script.guided_sampler(network, network, schedule, steps, 2.0, lambda s: int(s) in nothing), 2.0), plain)
    # 半個窗：與兩者都不同，而且前向的列數正好是「引導的步數 × 2 + 其餘的步數」
    for window, rows in (("first", 5 * 2 + 5), ("last", 5 * 2 + 5)):
        counted = _Counting(unet)
        half = sample(script.guided_sampler(counted, counted, schedule, steps, 2.0, script.window_active(sequence, window)), 2.0)
        assert counted.rows == rows * shape[0]
        assert not torch.equal(half, pure(unet, 2.0)) and not torch.equal(half, pure(unet, 1.0))
    # 跨網路的移植：條件的網路每一步一批，引導的網路每一步兩批
    base, guide = _Counting(unet), _Counting(dit)
    crossed = sample(script.guided_sampler(base, guide, schedule, steps, 2.0), 2.0)
    assert (base.rows, guide.rows) == (steps * shape[0], 2 * steps * shape[0]) and torch.isfinite(crossed).all()
    assert script.window_active(sequence, None) is None


# --------------------------------------------------------------------------------------
# 集合
# --------------------------------------------------------------------------------------


def test_set_ids_and_pairings_follow_the_grammar() -> None:
    """§4.8：`transplant_{base}{i}_{guide}{j}-ddim50-w{w}`，j = i + 1 mod 3；`window_{backbone}{i}_{first|last}-ddim50-w{w}`。"""
    transplants = gv.transplant_sets(2.0)
    assert [s.set_id for s in transplants] == [
        "transplant_unet0_unet1-ddim50-w2.0", "transplant_dit0_dit1-ddim50-w2.0",
        "transplant_unet0_dit1-ddim50-w2.0", "transplant_unet1_dit2-ddim50-w2.0", "transplant_unet2_dit0-ddim50-w2.0",
        "transplant_dit0_unet1-ddim50-w2.0", "transplant_dit1_unet2-ddim50-w2.0", "transplant_dit2_unet0-ddim50-w2.0",
    ]
    assert [s.kind for s in transplants] == ["control"] * 2 + ["cross"] * 6
    windows = gv.window_sets(2.0)
    assert len(windows) == 12 and windows[0].set_id == "window_unet0_first-ddim50-w2.0" and windows[-1].set_id == "window_dit2_last-ddim50-w2.0"
    assert all((s.base, s.base_seed) == (s.guide, s.guide_seed) and s.kind == "window" for s in windows)
    for item in transplants + windows:
        # 初始雜訊是條件網路的：這一組與它的兩個純格位逐張配對
        assert item.gen_seed == gen_seed(item.base_model, item.base_seed)
        assert item.reference_cell == f"{item.base_model}-ddim50-w2.0-s{item.base_seed}"
        assert item.origin_cell == f"{item.base_model}-ddim50-w1.0-s{item.base_seed}"
    assert len({item.tstr_seed for item in transplants + windows}) == 20
    assert gv.pure_cell_ids(2.0)["dit"] == [f"ddpm_dit_pixel-ddim50-w2.0-s{seed}" for seed in TRAIN_SEEDS]
    assert gv.network_labels() == ["unet0", "unet1", "unet2", "dit0", "dit1", "dit2"]
    # 冒煙只有一個種子：下一個種子就是它自己
    assert [s.set_id for s in gv.transplant_sets(2.0, (0,))][:3] == [
        "transplant_unet0_unet0-ddim50-w2.0", "transplant_dit0_dit0-ddim50-w2.0", "transplant_unet0_dit0-ddim50-w2.0"]


def test_the_two_windows_split_the_sequence_in_halves() -> None:
    sequence = list(ddim_timesteps(1000, gv.STEPS))
    first, last = gv.window_timesteps(sequence, "first"), gv.window_timesteps(sequence, "last")
    assert len(first) == len(last) == 25 and first | last == set(sequence) and not first & last
    # 取樣由高雜訊走向低雜訊：前半的每一步都比後半的任何一步吵
    assert min(first) > max(last)
    assert gv.window_timesteps([9, 6, 3], "first") == {9} and gv.window_timesteps([9, 6, 3], "last") == {6, 3}
    with pytest.raises(ValueError, match="時間窗"):
        gv.window_timesteps(sequence, "middle")


# --------------------------------------------------------------------------------------
# 量尺
# --------------------------------------------------------------------------------------


def _gaussian(mean: list[float]) -> tuple[torch.Tensor, torch.Tensor]:
    """共變異是單位矩陣的高斯：兩個這樣的分布之間的 FD 正好是均值之差的平方。"""
    return torch.tensor(mean, dtype=torch.float64), torch.eye(len(mean), dtype=torch.float64)


def test_the_midpoint_of_the_axis_reads_one_half() -> None:
    """O 在原點、A 在 (4, 0)。正中間的集合到兩端的 FD 都是軸的四分之一——拿 FD 當線性距離會說它「兩邊都很近」。"""
    origin, end = _gaussian([0.0, 0.0]), _gaussian([4.0, 0.0])
    axis = frechet_distance(*origin, *end)
    assert axis == pytest.approx(16.0)

    def place(point: list[float]) -> tuple[float, float]:
        stats = _gaussian(point)
        return gv.axis_position(frechet_distance(*origin, *stats), frechet_distance(*end, *stats), axis)

    middle = _gaussian([2.0, 0.0])
    assert frechet_distance(*origin, *middle) / axis == pytest.approx(0.25) and frechet_distance(*end, *middle) / axis == pytest.approx(0.25)
    assert place([2.0, 0.0]) == pytest.approx((0.5, 0.0))
    assert place([0.0, 0.0]) == pytest.approx((0.0, 0.0)) and place([4.0, 0.0]) == pytest.approx((1.0, 0.0))
    # 沿著軸走過頭：位置 1.6，仍在軸上
    assert place([6.4, 0.0]) == pytest.approx((1.6, 0.0))
    # 垂直離開軸 2（軸長的一半）：位置不變，離軸量是 (2/4)² = 0.25，正好在界線上
    position, off_axis = place([2.0, 2.0])
    assert (position, off_axis) == pytest.approx((0.5, 0.25)) and gv.on_axis(off_axis) and not gv.on_axis(off_axis + 1e-9)
    with pytest.raises(ValueError, match="沒有軸"):
        gv.axis_position(1.0, 1.0, 0.0)


def test_the_ruler_block_and_the_distance() -> None:
    block = gv.rulers(6.25, 2.25, 16.0)
    assert block == {"fd_origin": 6.25, "fd_reference": 2.25, "fd_axis": 16.0, "displacement": 2.5,
                     "position": pytest.approx(0.625), "off_axis": pytest.approx(0.0)}
    # 有限樣本下的 FD 可以是極小的負數
    assert gv.distance(-1e-12) == 0.0 and gv.distance(9.0) == 3.0


def test_displacements_and_the_precondition_come_from_the_distance_record() -> None:
    """D_U、D_D 是兩個骨幹各自的平均；前提是它們的差超過 t(0.975, 4) · s · √(2/3)。"""
    record = _stored_record()
    displacements = gv.pure_displacements(record, 2.0)
    assert displacements["unet"] == pytest.approx([4.0, 4.1, 4.2]) and displacements["dit"] == pytest.approx([6.4, 6.5, 6.6])
    reference = gv.displacement_reference(displacements)
    assert (reference["d_unet"], reference["d_dit"], reference["gap"]) == pytest.approx((4.1, 6.5, 2.4))
    assert reference["dof"] == 4 and reference["pooled_std"] == pytest.approx(0.1)
    assert reference["threshold"] == pytest.approx(2.776 * 0.1 * math.sqrt(2.0 / 3.0)) and reference["holds"] is True
    # 兩個骨幹分不開：差在門檻內
    close = gv.displacement_reference({"unet": [4.0, 4.4, 4.8], "dit": [4.3, 4.7, 5.1]})
    assert close["gap"] == pytest.approx(0.3) and close["holds"] is False
    # 一個種子沒有標準差：未定
    single = gv.displacement_reference({"unet": [4.0], "dit": [6.0]})
    assert single["holds"] is None and single["threshold"] is None and single["gap"] == pytest.approx(2.0)
    assert gv.fd_between(record, record["sets"][0], record["sets"][0]) == 0.0


def test_pixel_statistics_have_known_answers() -> None:
    flat = torch.full((6, 3, 4, 4), -1.0)
    flat[3:] = 1.0
    stats = gv.pixel_statistics(flat)
    # 一半全黑、一半全白：影像之間的亮度離散是 {0, 0, 0, 1, 1, 1} 的樣本標準差；影像之內沒有對比，也沒有邊緣
    assert stats["brightness_dispersion"] == pytest.approx(math.sqrt(0.3)) and stats["contrast"] == 0.0 and stats["neighbour_rms"] == 0.0
    board = torch.ones(2, 1, 4, 4)
    board[:, :, ::2, 1::2] = -1.0
    board[:, :, 1::2, ::2] = -1.0
    stats = gv.pixel_statistics(board)
    # 棋盤：每張的平均都是 0.5；每一對相鄰像素都差 1，均方根就是 1
    assert stats["brightness_dispersion"] == pytest.approx(0.0) and stats["neighbour_rms"] == pytest.approx(1.0)
    assert stats["contrast"] == pytest.approx(0.5 * math.sqrt(16.0 / 15.0))
    with pytest.raises(TypeError, match="浮點"):
        gv.pixel_statistics(torch.zeros(2, 1, 4, 4, dtype=torch.uint8))


# --------------------------------------------------------------------------------------
# 判讀
# --------------------------------------------------------------------------------------


def test_the_transplant_score_and_its_rules() -> None:
    """φ：0 是條件網路自己的位移，1 是引導向量來源那個骨幹的。"""
    assert gv.transplant_score(4.0, 4.0, 6.5, "unet") == pytest.approx(0.0) and gv.transplant_score(6.5, 4.0, 6.5, "unet") == pytest.approx(1.0)
    assert gv.transplant_score(6.5, 4.0, 6.5, "dit") == pytest.approx(0.0) and gv.transplant_score(4.0, 4.0, 6.5, "dit") == pytest.approx(1.0)
    assert gv.transplant_score(5.0, 4.0, 6.5, "unet") == pytest.approx(0.4) and gv.transplant_score(5.0, 4.0, 6.5, "dit") == pytest.approx(0.6)
    assert gv.transplant_score(5.0, 4.0, 4.0, "unet") is None
    third = 1.0 / 3.0
    # 有效性：兩組對照都在軸上而且 |φ| ≤ 1/3；界線算通過
    assert gv.transplant_validity({"unet": (third, 0.25), "dit": (-third, 0.0)}) is True
    assert gv.transplant_validity({"unet": (third + 1e-9, 0.0), "dit": (0.0, 0.0)}) is False
    assert gv.transplant_validity({"unet": (0.0, 0.26), "dit": (0.0, 0.0)}) is False
    assert gv.transplant_validity({"unet": (None, 0.0), "dit": (0.0, 0.0)}) is False
    assert gv.transplant_validity({"unet": (0.0, 0.0)}) is None and gv.transplant_validity({}) is None
    # 歸因
    assert gv.transplant_attribution([(0.9, 0.0), (2.0 / 3.0, 0.25), (1.2, 0.1)]) == "guidance_vector"
    assert gv.transplant_attribution([(0.1, 0.0), (third, 0.0), (-0.2, 0.2)]) == "conditional"
    assert gv.transplant_attribution([(0.9, 0.0), (0.5, 0.0)]) == "between"
    assert gv.transplant_attribution([(0.9, 0.0), (0.1, 0.0)]) == "between"
    # 有一組離軸：即使分數都夠高，也不貼標籤
    assert gv.transplant_attribution([(0.9, 0.0), (0.9, 0.3)]) == "between"
    assert gv.transplant_attribution([]) == "undetermined" and gv.transplant_attribution([(None, 0.0)]) == "undetermined"


def test_the_window_score_and_its_outcomes() -> None:
    assert gv.window_score(1.2, 2.4) == pytest.approx(0.5) and gv.window_score(1.0, 0.0) is None
    third, two_thirds = 1.0 / 3.0, 2.0 / 3.0
    assert gv.window_outcome(two_thirds, third) == "high_noise" and gv.window_outcome(third, two_thirds) == "low_noise"
    assert gv.window_outcome(0.9, 0.8) == "either" and gv.window_outcome(0.2, 0.1) == "both"
    assert gv.window_outcome(0.5, 0.1) == "inseparable" and gv.window_outcome(0.9, 0.5) == "inseparable"
    assert gv.window_outcome(None, 0.5) == "undetermined" and gv.window_outcome(0.5, None) == "undetermined"
    # 超過一半離軸才算「量尺的前提不成立」；正好一半不算
    assert gv.mostly_off_axis([0.3, 0.3, 0.0]) and not gv.mostly_off_axis([0.3, 0.0]) and not gv.mostly_off_axis([])


# --------------------------------------------------------------------------------------
# 類別掃描的分解
# --------------------------------------------------------------------------------------


def _orthogonal_part(vectors: torch.Tensor, classes: list[torch.Tensor]) -> torch.Tensor:
    """把 `vectors`（N, D）裡落在幾組類別預測之差上的部分拿掉；`classes` 的每一個是 (K, N, D)。"""
    contrasts = torch.cat([(c - c.mean(dim=0)).permute(1, 0, 2) for c in classes], dim=1)   # (N, 幾組 × K, D)
    q, _ = torch.linalg.qr(contrasts.transpose(1, 2))
    # 每一組的 K 個差只張出 K − 1 維；QR 多出來的那幾欄對應到零，投影照樣正確
    return vectors - (q @ (q.transpose(1, 2) @ vectors.unsqueeze(2))).squeeze(2)


def test_the_affine_projection_recovers_weights_and_the_off_hull_part() -> None:
    generator = torch.Generator().manual_seed(0)
    k, n, d = 10, 7, 48
    classes = torch.randn(k, n, d, generator=generator, dtype=torch.float64)
    weights = torch.softmax(torch.randn(n, k, generator=generator, dtype=torch.float64), dim=1)
    inside = torch.einsum("nk,knd->nd", weights, classes)
    off = _orthogonal_part(torch.randn(n, d, generator=generator, dtype=torch.float64), [classes])
    point, recovered, rank = gv.affine_projection(classes, inside + off)
    assert torch.allclose(point, inside, atol=1e-10) and torch.allclose(recovered, weights, atol=1e-10)
    assert rank.tolist() == [k - 1] * n and torch.allclose(recovered.sum(dim=1), torch.ones(n, dtype=torch.float64))
    # 包外的部分與任何兩個類別預測之差都正交
    residual = inside + off - point
    assert torch.allclose(torch.einsum("nd,knd->kn", residual, classes - classes[0]), torch.zeros(k, n, dtype=torch.float64), atol=1e-9)

    # 類別自己的預測本來就在包上：投影回它自己，權重是那一類的 one-hot
    hull = gv.affine_hull(classes)
    assert hull.rank.tolist() == [k - 1] * n
    for c in (0, 4):
        own_point, own_weights = gv.project_on_hull(hull, classes[c])
        assert torch.allclose(own_point, classes[c], atol=1e-10)
        assert torch.allclose(own_weights, torch.nn.functional.one_hot(torch.full((n,), c), k).double(), atol=1e-10)

    # 十個類別預測完全相同（高雜訊端的極限）：沒有方向可以定權重，投影就是那個共同的預測，權重退回均勻
    same = classes[:1].expand(k, n, d)
    point, recovered, rank = gv.affine_projection(same, inside)
    assert rank.tolist() == [0] * n and torch.allclose(point, classes[0]) and torch.allclose(recovered, torch.full((n, k), 0.1, dtype=torch.float64))
    # 兩個類別重合：少一個方向
    merged = classes.clone()
    merged[1] = merged[0]
    assert gv.affine_projection(merged, inside)[2].tolist() == [k - 2] * n


def test_the_four_bands_are_an_orthogonal_split() -> None:
    generator = torch.Generator().manual_seed(1)
    shape = (3, 32, 32)
    x = torch.randn(5, 3 * 32 * 32, generator=generator, dtype=torch.float64)
    bands = gv.band_powers(x, shape)
    assert bands.shape == (5, 4) and torch.allclose(bands.sum(dim=1), x.pow(2).mean(dim=1))

    def only(band: str, image: torch.Tensor) -> None:
        powers = gv.band_powers(image.reshape(1, -1).to(torch.float64), shape)[0]
        index = gv.BAND_NAMES.index(band)
        assert powers[index] == pytest.approx(float(image.pow(2).mean())) and powers.sum() == pytest.approx(float(powers[index]))

    rows = torch.arange(32).view(1, 32, 1).expand(3, 32, 32)
    cols = torch.arange(32).view(1, 1, 32).expand(3, 32, 32)

    def checker(block: int) -> torch.Tensor:
        return (((rows // block) + (cols // block)) % 2).double() * 2.0 - 1.0

    # 每個通道一個常數：全在「整張平均」
    only("mean", torch.tensor([0.5, -1.0, 2.0]).view(3, 1, 1).expand(3, 32, 32))
    # 8 × 8 的區塊棋盤（4 × 4 格）：全在「粗」；2 × 2 的（16 × 16 格）：全在「中」；逐像素的：全在「細」
    only("coarse", checker(8))
    only("medium", checker(2))
    only("fine", checker(1))
    with pytest.raises(ValueError, match="方形"):
        gv.band_powers(torch.zeros(1, 3 * 30 * 32), (3, 30, 32))


def test_the_plane_component_has_known_answers() -> None:
    generator = torch.Generator().manual_seed(2)
    a = torch.randn(4, 20, generator=generator, dtype=torch.float64)
    b = torch.randn(4, 20, generator=generator, dtype=torch.float64)
    inside = 0.7 * a - 1.3 * b
    assert torch.allclose(gv.plane_power(inside, a, b), inside.pow(2).mean(dim=1))
    stacked = torch.stack([a, b], dim=2)
    q, _ = torch.linalg.qr(stacked)
    c = torch.randn(4, 20, generator=generator, dtype=torch.float64)
    outside = c - (q @ (q.transpose(1, 2) @ c.unsqueeze(2))).squeeze(2)
    assert torch.allclose(gv.plane_power(outside, a, b), torch.zeros(4, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(gv.plane_power(inside + outside, a, b), inside.pow(2).mean(dim=1))


def test_the_sweep_accumulator_splits_the_guidance_vector() -> None:
    """兩個合成的「網路」共用同一個包外分量、各有自己的類別訊號：包內加包外等於引導向量，包外在兩個網路之間完全重現。"""
    generator = torch.Generator().manual_seed(3)
    shape, k, n = (1, 8, 8), 10, 12
    d = 64
    state = torch.randn(n, *shape, generator=generator, dtype=torch.float64)
    labels = torch.arange(n) % k
    classes = [torch.randn(k, n, d, generator=generator, dtype=torch.float64) for _ in range(2)]
    weights = [torch.softmax(torch.randn(n, k, generator=generator, dtype=torch.float64), dim=1) for _ in range(2)]
    off = _orthogonal_part(torch.randn(n, d, generator=generator, dtype=torch.float64), classes)
    uncond = [torch.einsum("nk,knd->nd", w, c) - off for w, c in zip(weights, classes)]

    accumulator = gv.SweepAccumulator(["a", "b"], shape)
    half = n // 2
    for part in (slice(0, half), slice(half, n)):   # 分兩批累計，結果與一次給完相同
        accumulator.add(state[part], labels[part], [c[:, part].reshape(k, -1, *shape) for c in classes],
                        [u[part].reshape(-1, *shape) for u in uncond])
    record = accumulator.record()
    assert record["images"] == n and record["full_rank"] == [1.0, 1.0]
    rows = torch.arange(n)
    for i in range(2):
        own = classes[i][labels, rows]
        guidance = own - uncond[i]
        assert record["guidance"][i] == pytest.approx(float(guidance.pow(2).mean()))
        assert record["outside"][i] == pytest.approx(float(off.pow(2).mean()))
        assert record["inside"][i] + record["outside"][i] == pytest.approx(record["guidance"][i])
        assert record["weight_true"][i] == pytest.approx(float(weights[i][rows, labels].mean()))
        assert record["between_class"][i] == pytest.approx(float((classes[i] - classes[i].mean(dim=0)).pow(2).mean()))
        assert record["plane"][i] == pytest.approx(float(gv.plane_power(guidance, state.reshape(n, -1), own).mean()))
        for part in gv.SWEEP_PARTS:
            assert sum(record["bands"][part][i]) == pytest.approx(record[part][i]) and record["gram"][part][i][i] == pytest.approx(record[part][i])
    # 包外的那一份兩個網路共用：內積就是它的能量；包內的各有各的，內積遠小於能量
    assert record["gram"]["outside"][0][1] == pytest.approx(record["outside"][0])
    assert abs(record["gram"]["inside"][0][1]) < 0.5 * record["inside"][0]
    with pytest.raises(ValueError, match="2 個網路"):
        accumulator.add(state, labels, classes[:1], uncond)
    with pytest.raises(ValueError, match="還沒有累計"):
        gv.SweepAccumulator(["a"], shape).record()


def test_the_split_stays_exact_where_directions_are_dropped() -> None:
    """類別預測只張出兩個像樣的方向、其餘七個小到被丟掉：權重不報，但包內加包外仍然恰好等於引導向量。

    兩份是同一個正交投影的兩半。若改用「條件預測減投影、投影減無條件預測」的寫法，有方向被丟掉時兩份不正交，
    相加會差到十萬分之幾，表上的「相加等於」就不成立。
    """
    generator = torch.Generator().manual_seed(8)
    shape, k, n, d = (1, 8, 8), 10, 9, 64
    strong = torch.randn(2, n, d, generator=generator, dtype=torch.float64)
    mix = torch.randn(k, 2, generator=generator, dtype=torch.float64)
    classes = (torch.randn(1, n, d, generator=generator, dtype=torch.float64)
               + torch.einsum("kj,jnd->knd", mix, strong)
               + 1e-5 * torch.randn(k, n, d, generator=generator, dtype=torch.float64))
    uncond = classes.mean(dim=0) + 0.3 * torch.randn(n, d, generator=generator, dtype=torch.float64)
    accumulator = gv.SweepAccumulator(["a"], shape)
    accumulator.add(torch.randn(n, *shape, generator=generator, dtype=torch.float64), torch.arange(n) % k,
                    [classes.reshape(k, n, *shape)], [uncond.reshape(n, *shape)])
    record = accumulator.record()
    assert gv.affine_hull(classes).rank.tolist() == [2] * n
    assert record["full_rank"] == [0.0] and record["weight_true"] == [None]
    assert record["inside"][0] > 0 and record["outside"][0] > 0
    assert record["inside"][0] + record["outside"][0] == pytest.approx(record["guidance"][0], rel=1e-12)
    for part in gv.SWEEP_PARTS:
        assert sum(record["bands"][part][0]) == pytest.approx(record[part][0], rel=1e-12)


# --------------------------------------------------------------------------------------
# 腳本：單位、閘門、量測
# --------------------------------------------------------------------------------------


def _stored_record(lengths: dict[str, list[float]] | None = None, swaps: dict[tuple[str, str], tuple[float, float]] | None = None) -> dict:
    """合成的補記：每個集合是歐氏空間裡的一個點，FD 就是兩點距離的平方。

    每個網路的 w = 1 格位在自己的原點（彼此相距很遠），引導軸沿同一個方向；它在主值的格位離原點 `lengths[骨幹][種子]`，
    其餘的 w 依 (w − 1) 等比例排在軸上。交換集合由 `swaps[(條件骨幹, 無條件骨幹)] = (位置, 離軸量)` 放在條件網路的軸上。
    """
    lengths = lengths or {"unet": [4.0, 4.1, 4.2], "dit": [6.4, 6.5, 6.6]}
    swaps = swaps or {("unet", "unet"): (1.0, 0.0), ("dit", "dit"): (1.0, 0.0), ("unet", "dit"): (1.6, 0.09), ("dit", "unet"): (0.65, 0.04)}
    evaluation = get_profile(False).evaluation
    points: dict[str, torch.Tensor] = {}

    def origin(backbone: str, seed: int) -> torch.Tensor:
        point = torch.zeros(8, dtype=torch.float64)
        point[list(gb.BACKBONES).index(backbone) * 3 + seed] = 1000.0
        return point

    def along(backbone: str, seed: int, position: float, off_axis: float = 0.0, w: float = evaluation.w_main) -> torch.Tensor:
        scale = lengths[backbone][seed] * (w - 1.0) / (evaluation.w_main - 1.0)
        point = origin(backbone, seed)
        point[6] += position * scale
        point[7] += math.sqrt(off_axis) * scale
        return point

    for backbone in gb.BACKBONES:
        for seed in TRAIN_SEEDS:
            for w in evaluation.w_grid:
                points[gb.pure_cell_id(backbone, seed, w)] = along(backbone, seed, 1.0, w=w)
    for item in gb.swap_sets():
        position, off_axis = swaps[(item.cond, item.uncond)]
        points[item.set_id] = along(item.cond, item.cond_seed, position, off_axis, w=item.w)
    names = list(points)
    stacked = torch.stack([points[name] for name in names])
    fd = (stacked.unsqueeze(1) - stacked.unsqueeze(0)).pow(2).sum(dim=2)
    pixel = {name: {"brightness_dispersion": 0.10, "contrast": 0.20, "neighbour_rms": 0.05} for name in names}
    return {"kind": "distances", "name": "stored", "sets": names, "fd": fd.tolist(), "fd_real": {name: 30.0 for name in names}, "pixel": pixel}


def _set_record(item: gv.GuidedSet, length: float, position: float, off_axis: float = 0.0, valid: bool = True) -> dict:
    """一組移植或時間窗的合成紀錄：落在條件網路的軸上 `position` 的地方（軸長 `length`），離軸量 `off_axis`。"""
    rulers = gv.rulers(length**2 * (position**2 + off_axis), length**2 * ((position - 1.0) ** 2 + off_axis), length**2)
    record = {"set_id": item.set_id, "kind": item.kind, "w": item.w, "valid": valid, "rulers": rulers,
              "pixel": {"brightness_dispersion": 0.12, "contrast": 0.22, "neighbour_rms": 0.06},
              "features": {"fd": 30.0, "prdc": {"coverage": 0.8}}, "tstr": {"accuracy": 0.6}, "trts": {"accuracy": 0.9}}
    if item.window is not None:
        record["window"] = item.window
    else:
        rulers["fd_guide"] = 9.0
    return record


LENGTHS = {"unet": [4.0, 4.1, 4.2], "dit": [6.4, 6.5, 6.6]}
D_UNET, D_DIT = 4.1, 6.5


def _write_vector_inputs(directory, *, control: float = 1.0, cross: float | None = 0.9, off_axis: float = 0.0,
                         windows: dict[str, dict[str, float]] | None = None, sweeps: bool = True) -> None:  # noqa: ANN001
    """主資料集目錄裡 Phase 18 的合成紀錄。

    `control`：對照落在自己軸上的位置（1 是與條件網路自己的格位重合），對照一律在軸上。`cross`：跨骨幹移植的 φ（None 是沒有跑）。
    `windows[窗][骨幹]`：那個窗下每個網路落在自己軸上的位置。`off_axis`：跨骨幹的移植與時間窗的離軸量。
    """
    root = directory / "results/phase18/guidance_vector"
    write_json(root / "distances/stored.json", _stored_record())
    gap = D_DIT - D_UNET
    for item in gv.transplant_sets(2.0):
        length = LENGTHS[item.base][item.base_seed]
        if item.kind == "control":
            position = control
        elif cross is None:
            continue
        else:
            target = D_UNET + cross * gap if item.base == "unet" else D_DIT - cross * gap
            position = math.sqrt((target / length) ** 2 - off_axis)
        write_json(root / "sets" / f"{item.set_id}.json",
                   _set_record(item, length, position, 0.0 if item.kind == "control" else off_axis))
    names = []
    for item in gv.window_sets(2.0):
        if windows is None:
            break
        names.append(item.set_id)
        write_json(root / "sets" / f"{item.set_id}.json",
                   _set_record(item, LENGTHS[item.base][item.base_seed], windows[item.window][item.base], off_axis))
    if names:
        # 時間窗的集合兩兩之間的距離：同一個窗下兩個骨幹相距 3，其餘的不讀
        size = len(names)
        fd = [[0.0 if i == j else 9.0 for j in range(size)] for i in range(size)]
        write_json(root / "distances/windows.json", {"kind": "distances", "name": "windows", "sets": names, "fd": fd})
    if sweeps:
        write_json(root / "sweeps/real.json", _sweep_record("real"))
        for backbone, model in gb.BACKBONES.items():
            for seed in TRAIN_SEEDS:
                record = {**_sweep_record("trajectory"), "model": model, "train_seed": seed, "w": 2.0}
                write_json(root / "sweeps" / f"trajectory_{model}_s{seed}_w2.0.json", record)


def _sweep_record(kind: str) -> dict:
    """合成的類別掃描紀錄，數字直接給：U-Net 的引導能量 1.0（包內 0.8、包外 0.2），DiT 的 3.0（包內 1.0、包外 2.0）。

    跨種子的內積：U-Net 的包內 0.6、包外 0；DiT 的包內 0.7、包外 1.5。所以 DiT 多出來的 2.0 拆成
    包內重現 +0.1、包內種子自己的 +0.1、包外重現 +1.5、包外種子自己的 +0.3。
    """
    networks = gv.network_labels()
    unet = [i for i, name in enumerate(networks) if name.startswith("unet")]

    def per_network(u: float, d: float) -> list[float]:
        return [u if i in unet else d for i in range(len(networks))]

    def gram(own: tuple[float, float], shared: tuple[float, float], across: float) -> list[list[float]]:
        return [[(own[0] if i in unet else own[1]) if i == j
                 else ((shared[0] if i in unet else shared[1]) if (i in unet) == (j in unet) else across)
                 for j in range(len(networks))] for i in range(len(networks))]

    def bands(u: list[float], d: list[float]) -> list[list[float]]:
        return [u if i in unet else d for i in range(len(networks))]

    statistics = {}
    for t in (300, 700):
        statistics[str(t)] = {
            "images": 40,
            "guidance": per_network(1.0, 3.0), "inside": per_network(0.8, 1.0), "outside": per_network(0.2, 2.0),
            "between_class": per_network(0.5, 0.6), "plane": per_network(0.1, 1.5),
            # t = 700：DiT 的十個類別預測太接近，有一個網路的權重定不出來
            "weight_true": per_network(0.7, 0.6), "full_rank": per_network(1.0, 1.0 if t == 300 else 0.9),
            "bands": {"guidance": bands([0.1, 0.2, 0.3, 0.4], [1.5, 0.5, 0.5, 0.5]),
                      "inside": bands([0.2, 0.2, 0.2, 0.2], [0.25, 0.25, 0.25, 0.25]),
                      "outside": bands([0.05, 0.05, 0.05, 0.05], [0.5, 0.5, 0.5, 0.5])},
            "gram": {"guidance": gram((1.0, 3.0), (0.6, 2.2), 0.866), "inside": gram((0.8, 1.0), (0.6, 0.7), 0.3),
                     "outside": gram((0.2, 2.0), (0.0, 1.5), 0.0)},
        }
    return {"kind": kind, "networks": networks, "timesteps": [300, 700], "n_images": 40, "bands": list(gv.BAND_NAMES), "statistics": statistics}


def test_the_phase18_units_follow_the_phase17_ones(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    script = load_script("dit_guidance")
    units = script.vector_units(2.0)
    assert [u.name for u in units[:8]] == ["distances-stored", "sweep-real"] + [
        f"sweep-trajectory_{model}_s{seed}_w2.0" for model in gb.BACKBONES.values() for seed in TRAIN_SEEDS]
    assert [u.kind for u in units].count("transplant_control") == 2 and [u.kind for u in units].count("transplant_cross") == 6
    assert [u.kind for u in units].count("window") == 12 and units[-1].name == "distances-windows" and len(units) == 29
    # 對照排在跨骨幹的移植之前：規則要先有對照才能判斷
    kinds = [u.kind for u in units]
    assert kinds.index("transplant_control") < kinds.index("transplant_cross") < kinds.index("window") < kinds.index("distances_windows")
    assert units[0].record.as_posix() == "results/phase18/guidance_vector/distances/stored.json"
    assert units[1].record.as_posix() == "results/phase18/guidance_vector/sweeps/real.json"
    control = next(u for u in units if u.kind == "transplant_control")
    assert control.record.as_posix() == "results/phase18/guidance_vector/sets/transplant_unet0_unet1-ddim50-w2.0.json"
    assert control.guided.set_id == control.name and control.swap is None
    everything = script.all_units(2.0)
    assert everything[:37] == script.branch_units() and everything[37:] == units
    assert script.vector_sets_root(False).as_posix() == "generated/phase18" and script.vector_sets_root(True).as_posix() == "generated/smoke/phase18"
    assert [u.name for u in script.select(everything, "transplant_*")] == [s.set_id for s in gv.transplant_sets(2.0)]


def test_unit_status_follows_the_precondition_and_the_controls(tmp_path, monkeypatch) -> None:
    """補記還沒做就什麼都不能判斷；前提不成立，移植與時間窗都不跑；跨骨幹的移植另外要對照通過。"""
    monkeypatch.chdir(tmp_path)
    script = load_script("dit_guidance")
    units = {u.kind: u for u in script.vector_units(2.0)}
    Gate, validity = script.Gate, {}
    for kind in ("distances_stored", "sweep_real", "sweep_trajectory"):
        assert script.status(units[kind], validity, Gate()) == "missing" and script.status(units[kind], validity, Gate(False, False, False)) == "missing"
    for kind in ("transplant_control", "transplant_cross", "window", "distances_windows"):
        assert script.status(units[kind], validity) == "waiting"
        assert script.status(units[kind], validity, Gate(False, None, False)) == "withheld"
    passed = Gate(True, None, False)
    assert script.status(units["transplant_control"], validity, passed) == "missing" and script.status(units["window"], validity, passed) == "missing"
    assert script.status(units["transplant_cross"], validity, passed) == "waiting"
    assert script.status(units["transplant_cross"], validity, Gate(True, False, False)) == "withheld"
    assert script.status(units["transplant_cross"], validity, Gate(True, True, False)) == "missing"
    assert script.status(units["distances_windows"], validity, Gate(True, True, False)) == "waiting"
    assert script.status(units["distances_windows"], validity, Gate(True, False, True)) == "missing"
    units["window"].record.parent.mkdir(parents=True)
    units["window"].record.write_text("{}", encoding="utf-8")
    assert script.status(units["window"], validity, Gate(False, None, False)) == "done"
    # 依規則不跑的不算缺
    everything = script.vector_units(2.0)
    assert not any(u.kind == "transplant_cross" for u in script.pending(everything, validity, Gate(True, False, False)))
    assert script.explain(units["transplant_cross"], "withheld") == "不跑（前提或對照沒有通過）"
    assert script.explain(units["distances_windows"], "waiting") == "等時間窗的集合"


def test_the_gate_is_read_from_the_records(primary_dir) -> None:
    script = load_script("dit_guidance")
    assert script.current_gate(2.0) == script.Gate(None, None, False)
    root = primary_dir / "results/phase18/guidance_vector"
    write_json(root / "distances/stored.json", _stored_record())
    assert script.current_gate(2.0) == script.Gate(True, None, False)
    controls = [s for s in gv.transplant_sets(2.0) if s.kind == "control"]
    write_json(root / "sets" / f"{controls[0].set_id}.json", _set_record(controls[0], 4.0, 1.0))
    assert script.current_gate(2.0).transplant is None
    # 第二組對照的位置 1.2：D = 7.68，φ = (6.5 − 7.68)/2.4 = −0.49，超出 1/3
    write_json(root / "sets" / f"{controls[1].set_id}.json", _set_record(controls[1], 6.4, 1.2))
    assert script.current_gate(2.0) == script.Gate(True, False, False)
    (root / "sets" / f"{controls[1].set_id}.json").unlink()
    write_json(root / "sets" / f"{controls[1].set_id}.json", _set_record(controls[1], 6.4, 1.0))
    assert script.current_gate(2.0) == script.Gate(True, True, False)
    # 有非有限值的對照量不出位移：不通過
    (root / "sets" / f"{controls[1].set_id}.json").unlink()
    write_json(root / "sets" / f"{controls[1].set_id}.json", _set_record(controls[1], 6.4, 1.0, valid=False))
    assert script.current_gate(2.0).transplant is False
    # 在軸上的位置對，但離軸太遠：不通過
    (root / "sets" / f"{controls[1].set_id}.json").unlink()
    write_json(root / "sets" / f"{controls[1].set_id}.json", _set_record(controls[1], 6.4, 0.9, off_axis=0.3))
    assert script.current_gate(2.0).transplant is False
    for item in gv.window_sets(2.0):
        write_json(root / "sets" / f"{item.set_id}.json", _set_record(item, 4.0, 0.5))
    assert script.current_gate(2.0).windows is True
    # 兩個骨幹分不開：前提不成立，後面的單位全部不跑
    (root / "distances/stored.json").unlink()
    write_json(root / "distances/stored.json", _stored_record({"unet": [4.0, 4.4, 4.8], "dit": [4.3, 4.7, 5.1]}))
    gate = script.current_gate(2.0)
    assert gate.precondition is False
    assert {script.status(u, {}, gate) for u in script.vector_units(2.0) if u.kind == "transplant_cross"} == {"withheld"}


def test_the_script_never_overwrites_a_record(primary_dir) -> None:
    """§2.4 第 3 條：有紀錄的單位是 done，而且寫檔的那一層本身也拒絕覆寫。"""
    script = load_script("dit_guidance")
    unit = script.vector_units(2.0)[0]
    write_json(unit.record, {"kind": "distances"})
    assert script.status(unit, {}, script.Gate()) == "done" and unit not in script.pending([unit], {}, script.Gate())
    with pytest.raises(FileExistsError):
        write_json(unit.record, {"kind": "distances"})


class _BlockJudge:
    """假的 judge：特徵是影像切成 4 × 4 格的區塊平均。`embed` 的介面與真的相同。"""

    def eval(self) -> "_BlockJudge":
        return self

    def embed(self, images: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.adaptive_avg_pool2d(images, 4).flatten(1)


def test_measured_sets_give_a_symmetric_distance_matrix() -> None:
    from genlab.data import Split
    from genlab.eval.feature_metrics import feature_stats

    script = load_script("dit_guidance")
    generator = torch.Generator().manual_seed(4)
    labels = torch.arange(60) % 10

    def split(shift: float) -> Split:
        return Split(images=(torch.rand(60, 1, 28, 28, generator=generator) * 0.5 + shift).clamp(-1.0, 1.0), labels=labels)

    sets = {"a": split(-0.6), "b": split(-0.2), "c": split(0.3)}
    judge, loads = _BlockJudge(), []

    def loader(name: str):  # noqa: ANN202
        def load() -> Split:
            loads.append(name)
            return sets[name]
        return load

    real = script.set_stats(judge, split(0.0), 1e-6, "cpu")
    measured = script.measure_sets([(name, loader(name)) for name in sets], judge, real, 1e-6, "cpu")
    assert measured["sets"] == ["a", "b", "c"] and loads == ["a", "b", "c"]
    stats = {name: feature_stats(judge.embed(s.images), ridge=1e-6) for name, s in sets.items()}
    names = list(sets)
    # 每一格都是那兩個集合直接算出來的 FD（清單裡排在前面的當參考分布），對角線是 0
    for i, first in enumerate(names):
        assert measured["fd"][i][i] == 0.0
        for j, second in enumerate(names):
            if i < j:
                expected = frechet_distance(*stats[first], *stats[second])
                assert measured["fd"][i][j] == pytest.approx(expected) and measured["fd"][j][i] == measured["fd"][i][j]
    # 均值相差越多的兩組距離越大
    assert measured["fd"][0][2] > measured["fd"][0][1] > 0 and measured["fd"][0][2] > measured["fd"][1][2]
    assert measured["fd_real"]["b"] == pytest.approx(frechet_distance(*real, *stats["b"]))
    assert set(measured["pixel"]["a"]) == {"brightness_dispersion", "contrast", "neighbour_rms"}
    # 量尺：c 當起點、a 當終點，b 落在兩者之間
    block = script.set_rulers(stats["b"], stats["c"], stats["a"], real)
    assert 0.0 < block["position"] < 1.0 and block["displacement"] == pytest.approx(math.sqrt(block["fd_origin"]))
    assert block["fd_origin"] == pytest.approx(frechet_distance(*stats["c"], *stats["b"]))
    assert block["fd_reference"] == pytest.approx(frechet_distance(*stats["a"], *stats["b"]))
    assert block["fd_axis"] == pytest.approx(frechet_distance(*stats["c"], *stats["a"]))
    # 引導網路自己那一格是另一個集合：到它的 FD 另外算，不是到終點的那一個
    assert block["fd_guide"] == pytest.approx(measured["fd_real"]["b"]) and block["fd_guide"] != block["fd_reference"]
    assert "fd_guide" not in script.set_rulers(stats["b"], stats["c"], stats["a"])

    # 已存的集合要重現它的紀錄：差在容許之內通過，差太多就拒絕並說是哪一組
    script.verify_stored(measured["fd_real"], {"a": measured["fd_real"]["a"] * (1.0 + 1e-6)})
    with pytest.raises(RuntimeError, match="b：重算"):
        script.verify_stored(measured["fd_real"], {"a": measured["fd_real"]["a"], "b": measured["fd_real"]["b"] * 1.01})


def test_batch_agreement_counts_identical_pixels() -> None:
    script = load_script("dit_guidance")
    a = torch.tensor([[0, 10, 255, 7]], dtype=torch.uint8)
    b = torch.tensor([[0, 11, 250, 7]], dtype=torch.uint8)
    assert script.batch_agreement(a, a) == (1.0, 0) and script.batch_agreement(a, b) == (0.5, 5)


@pytest.mark.smoke
def test_a_transplant_set_the_rulers_and_the_sweeps_end_to_end(fake_test) -> None:
    """冒煙：兩個小網路各當一個骨幹，走一次移植的生成與量尺、時間窗、集合之間的距離，與兩種類別掃描。"""
    from genlab.data import Split, from_uint8
    from genlab.eval.classifier_metrics import train_classifier
    from genlab.generate import generate_set

    script = load_script("dit_guidance")
    unet, dit, profile = _tiny_networks()
    schedule = NoiseSchedule(profile.schedule, device="cpu")
    test = Split(images=fake_test.images, labels=fake_test.labels)
    judge, _ = train_classifier(
        test, epochs=profile.judge.epochs, lr=profile.judge.lr, batch_size=profile.judge.batch_size, seed=profile.judge.seed,
        device="cpu", cosine_decay=profile.judge.cosine_decay, config=profile.classifier,
    )
    steps, ridge = 5, profile.evaluation.fd_ridge
    sequence = list(ddim_timesteps(schedule.num_timesteps, steps))

    def generate(sampler, w: float) -> tuple[Split, dict]:  # noqa: ANN001
        images, labels, generation = generate_set(
            sampler, sample_shape=profile.data.image_shape, n_per_class=profile.evaluation.images_per_class,
            batch_size=profile.evaluation.generation_batch, gen_seed=3, w=w, device="cpu",
        )
        return Split(images=from_uint8(images), labels=labels), generation

    def pure(network, w: float) -> Split:  # noqa: ANN001
        def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
            return ddim_sample(network, schedule, shape, labels, steps=steps, w=w, generator=generator, device=device)
        return generate(sampler, w)[0]

    def stats(split: Split):  # noqa: ANN202
        return script.set_stats(judge, split, ridge, "cpu")

    origin, reference = pure(unet, 1.0), pure(unet, 2.0)
    # 同一個網路的移植就是它自己的格位：位置 1、離軸 0
    same, _ = generate(script.guided_sampler(unet, unet, schedule, steps, 2.0), 2.0)
    assert torch.equal(same.images, reference.images)
    block = script.set_rulers(stats(same), stats(origin), stats(reference))
    assert block["position"] == pytest.approx(1.0, abs=1e-6) and block["off_axis"] == pytest.approx(0.0, abs=1e-6) and block["displacement"] > 0
    # 整段都關的時間窗就是 w = 1 的格位：位置 0
    nothing = frozenset()
    off, _ = generate(script.guided_sampler(unet, unet, schedule, steps, 2.0, lambda s: int(s) in nothing), 2.0)
    assert torch.equal(off.images, origin.images)
    # 跨骨幹的移植與半個窗：有限、有量尺
    cross, generation = generate(script.guided_sampler(unet, dit, schedule, steps, 2.0), 2.0)
    assert generation["nonfinite_count"] == 0 and not torch.equal(cross.images, reference.images)
    block = script.set_rulers(stats(cross), stats(origin), stats(reference), stats(pure(dit, 2.0)))
    assert set(block) == {"fd_origin", "fd_reference", "fd_axis", "displacement", "position", "off_axis", "fd_guide"}
    assert all(math.isfinite(value) for value in block.values()) and block["fd_axis"] > 0
    half, generation = generate(script.guided_sampler(unet, unet, schedule, steps, 2.0, script.window_active(sequence, "first")), 2.0)
    assert generation["nonfinite_count"] == 0 and not torch.equal(half.images, reference.images) and not torch.equal(half.images, origin.images)
    scored = script.score_set(cross, judge, test, profile, 11, "cpu")
    assert set(scored) == {"tstr", "trts", "features"} and scored["features"]["fd"] > 0

    measured = script.measure_sets([("origin", lambda: origin), ("reference", lambda: reference), ("half", lambda: half)],
                                   judge, stats(test), ridge, "cpu")
    assert measured["fd"][0][1] == pytest.approx(block["fd_axis"]) and len(measured["fd_real"]) == 3
    assert script.first_batch(script.guided_sampler(unet, unet, schedule, steps, 2.0), profile, 3, 2.0, "cpu").dtype == torch.uint8

    # 類別掃描：兩個網路、真實影像加噪後的點
    names, classes = ["unet0", "dit0"], profile.unet.num_classes
    real = script.sweep_real_record([unet, dit], names, script.first_per_class(test, 3), schedule, (10, 30), 16, classes, "cpu")
    assert real["networks"] == names and real["n_images"] == 30 and set(real["statistics"]) == {"10", "30"} and real["bands"] == list(gv.BAND_NAMES)
    for stat in real["statistics"].values():
        for i in range(2):
            assert stat["guidance"][i] > 0 and stat["inside"][i] + stat["outside"][i] == pytest.approx(stat["guidance"][i])
            assert sum(stat["bands"]["guidance"][i]) == pytest.approx(stat["guidance"][i]) and 0.0 <= stat["full_rank"][i] <= 1.0
            assert stat["plane"][i] <= stat["guidance"][i] * (1.0 + 1e-9)
    again = script.sweep_real_record([unet, dit], names, script.first_per_class(test, 3), schedule, (10, 30), 16, classes, "cpu")
    assert again["statistics"] == real["statistics"]  # 雜訊由具名的種子決定

    # 軌跡上的點：與 Phase 17 的分支紀錄用同一個種子的鍵時，兩份紀錄描述的是同一批狀態，引導向量的能量互相對得上
    shape = profile.data.image_shape
    sweep = script.sweep_trajectory_record(unet, [unet, dit], names, schedule, shape, 1, 10, 2.0, "phase17|test", 8, classes, "cpu")
    labels = gb.branch_labels(seeds=(0,))
    branch = script.trajectory_record(unet, [unet, dit], labels, schedule, shape, 1, 10, 2.0, "phase17|test", 8, "cpu")
    assert sweep["timesteps"] == branch["timesteps"] and sweep["n_images"] == branch["n_images"] == 10 and sweep["seed"] == branch["seed"]
    for t in sweep["timesteps"]:
        gram = branch["gram"][str(t)]
        for i, name in enumerate(names):
            expected = gb.difference_power(gram, labels, f"{name}:cond", f"{name}:uncond")
            assert sweep["statistics"][str(t)]["guidance"][i] == pytest.approx(expected, rel=1e-6)
        inner = gb.guidance_inner(gram, labels, ("unet0:cond", "unet0:uncond"), ("dit0:cond", "dit0:uncond"))
        assert sweep["statistics"][str(t)]["gram"]["guidance"][0][1] == pytest.approx(inner, rel=1e-6, abs=1e-12)


@pytest.mark.smoke
def test_every_phase18_unit_runs_through_the_driver_in_smoke_mode(tmp_path, monkeypatch, fake_test, capsys) -> None:
    """冒煙：`--check`、`--run`、`--dry-run` 走的那幾個函式，用小網路把 Phase 18 的每一個單位各跑一次。

    上面的測試直接呼叫量測的函式；這一條走的是驅動本身（`Context`、`run_unit`、`guided_record`、兩種距離紀錄），
    那一層寫錯的話，要到 GPU 上跑了才會知道。冒煙模式不寫紀錄，集合存在 `generated/smoke/phase18/`。
    """
    import types

    from genlab.data import Split
    from genlab.eval.classifier_metrics import train_classifier

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    script = load_script("dit_guidance")
    unet, dit, profile = _tiny_networks()
    test = Split(images=fake_test.images, labels=fake_test.labels)
    judge, _ = train_classifier(
        test, epochs=profile.judge.epochs, lr=profile.judge.lr, batch_size=profile.judge.batch_size, seed=profile.judge.seed,
        device="cpu", cosine_decay=profile.judge.cosine_decay, config=profile.classifier,
    )
    networks = {"ddpm_unet_pixel": unet, "ddpm_dit_pixel": dit}
    monkeypatch.setattr(script.registry, "load_trained", lambda name, *args, **kwargs: types.SimpleNamespace(network=networks[name]))
    monkeypatch.setattr(script, "load_judge", lambda *args, **kwargs: judge)
    monkeypatch.setattr(script, "load_split", lambda *args, **kwargs: test)

    ctx = script.Context(True)
    ctx.steps = 5   # 冒煙設定的 T 是 50；五步就夠走完流程
    assert ctx.seeds == (0,) and ctx.names == ["unet0", "dit0"] and ctx.w_main == 2.0
    # `--check`：包裝退化成純模型的三種情形，兩個骨幹
    assert script.do_check(ctx) == 0
    assert capsys.readouterr().out.count("通過") == 6

    units = script.vector_units(ctx.w_main, ctx.seeds)
    assert [u.kind for u in units] == (["distances_stored", "sweep_real"] + ["sweep_trajectory"] * 2 + ["transplant_control"] * 2
                                       + ["transplant_cross"] * 2 + ["window"] * 4 + ["distances_windows"])
    # 把每個單位算出來的紀錄留下來看（冒煙模式不寫檔）
    records: dict[str, dict] = {}
    compute = script.run_unit

    def keep(unit, context) -> dict:  # noqa: ANN001
        records[unit.name] = compute(unit, context)
        return records[unit.name]

    monkeypatch.setattr(script, "run_unit", keep)
    assert script.do_run(units, ctx) == 0
    out = capsys.readouterr().out
    assert "失敗" not in out and out.count("smoke 模式：不寫入紀錄") == len(units) and len(records) == len(units)
    # 沒有任何紀錄；八組集合都存下來了
    assert not (tmp_path / "results").exists()
    stored = sorted(path.stem for path in (tmp_path / "generated/smoke/phase18").glob("*.pt"))
    assert stored == sorted(u.name for u in units if u.guided is not None) and len(stored) == 8

    # 每一種單位的紀錄都組得起來、欄位齊全
    by_kind = {u.kind: u for u in units}
    record = records[by_kind["transplant_cross"].name]
    assert record["kind"] == "cross" and record["base"]["backbone"] != record["guide"]["backbone"] and record["valid"] is True
    assert set(record["rulers"]) == {"fd_origin", "fd_reference", "fd_axis", "displacement", "position", "off_axis", "fd_guide"}
    assert set(record["pixel"]) == {"brightness_dispersion", "contrast", "neighbour_rms"} and "window" not in record
    assert record["reference_cell"].endswith("-ddim50-w2.0-s0") and record["origin_cell"].endswith("-ddim50-w1.0-s0")
    assert record["metadata"]["seeds"]["gen"] == by_kind["transplant_cross"].guided.gen_seed
    assert set(record) >= {"tstr", "trts", "features", "generation", "generated_file", "sampler", "steps", "w"}
    # 對照：條件預測與引導向量在冒煙模式是同一個網路（只有一個種子），所以它就是那個網路自己的格位——位置 1、離軸 0
    record = records[by_kind["transplant_control"].name]
    assert record["kind"] == "control" and record["rulers"]["position"] == pytest.approx(1.0, abs=1e-6)
    assert record["rulers"]["off_axis"] == pytest.approx(0.0, abs=1e-6)
    record = records[by_kind["window"].name]
    assert record["kind"] == "window" and record["window"] == "last" and len(record["guided_timesteps"]) == 3 and "fd_guide" not in record["rulers"]
    assert record["base"] == record["guide"]
    record = records["distances-stored"]
    # 冒煙模式沒有已存的格位：當場生成兩個骨幹在 w 網格上的純格位，沒有交換集合
    assert record["name"] == "stored" and len(record["sets"]) == 2 * len(profile.evaluation.w_grid) and len(record["fd"]) == len(record["sets"])
    displacements = gv.pure_displacements(record, ctx.w_main, ctx.seeds)
    assert all(value > 0 for values in displacements.values() for value in values)
    record = records["distances-windows"]
    assert record["name"] == "windows" and len(record["sets"]) == 4 and record["w"] == 2.0
    record = records[by_kind["sweep_trajectory"].name]
    assert record["kind"] == "trajectory" and record["model"] == "ddpm_dit_pixel" and record["networks"] == ["unet0", "dit0"]
    assert record["seed_key"] == "phase17|branches|trajectory|ddpm_dit_pixel|s0"
    assert records["sweep-real"]["kind"] == "real" and records["sweep-real"]["n_images"] == 100

    # `--dry-run`：每一種配對量一批、類別掃描量一批
    assert script.do_dry_run(units, {}, script.Gate(), ctx) == 0
    out = capsys.readouterr().out
    assert "待執行 13 個" in out and out.count("秒／組") == 8 and "類別掃描 3 個" in out and "GPU-小時" in out


def test_the_stored_sets_are_measured_and_checked_against_their_records(primary_dir, monkeypatch) -> None:
    """既有集合的補記（非冒煙的那一支）：讀已存的格位與有紀錄的交換集合，重算的 FD 對不上紀錄就拒絕、什麼都不寫。"""
    from genlab.data import Split
    from genlab.generate import load_generated, save_generated

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    script = load_script("dit_guidance")
    profile = get_profile(False)
    generator = torch.Generator().manual_seed(6)
    judge = _BlockJudge()
    real = Split(images=torch.rand(40, *profile.data.image_shape, generator=generator) * 2.0 - 1.0, labels=torch.arange(40) % 10)
    monkeypatch.setattr(script, "load_judge", lambda *args, **kwargs: judge)
    monkeypatch.setattr(script, "load_split", lambda *args, **kwargs: real)
    ctx = script.Context(False)
    assert ctx.seeds == TRAIN_SEEDS and ctx.steps == 50

    def store(name: str, level: float, root=None) -> float:  # noqa: ANN001
        """存一個小集合，回傳它對真實資料的 FD（紀錄裡該有的那個數）。"""
        images = (torch.rand(20, *profile.data.image_shape, generator=generator) * 255.0 * level).to(torch.uint8)
        kwargs = {} if root is None else {"root": root}
        save_generated(name, images, torch.arange(20) % 10, metadata={}, generation={}, **kwargs)
        return frechet_distance(*ctx.real_stats, *ctx.stats(load_generated(name, **kwargs)))

    cells = [gb.pure_cell_id(backbone, seed, w) for backbone in gb.BACKBONES for seed in TRAIN_SEEDS for w in profile.evaluation.w_grid]
    unit = script.vector_units(ctx.w_main)[0]
    with pytest.raises(FileNotFoundError, match="先跑矩陣階段"):
        script.run_unit(unit, ctx)
    for index, cell_id in enumerate(cells):
        fd = store(cell_id, 0.5 + 0.01 * index)
        write_json(primary_dir / "results/cells" / f"{cell_id}.json", {"cell_id": cell_id, "features": {"fd": fd}})
    # 兩組交換有紀錄，其餘的沒有：只量有紀錄的
    swaps = [item.set_id for item in gb.swap_sets()[:2]]
    for name in swaps:
        fd = store(name, 0.9, script.sets_root(False))
        write_json(primary_dir / "results/phase17/dit_guidance/swaps" / f"{name}.json", {"set_id": name, "features": {"fd": fd}})

    record = script.run_unit(unit, ctx)
    assert record["kind"] == "distances" and record["name"] == "stored" and record["sets"] == cells + swaps
    assert len(record["fd"]) == 38 and all(len(row) == 38 for row in record["fd"]) and set(record["pixel"]) == set(record["sets"])
    assert record["metadata"]["seeds"] == {"train": None, "gen": None, "tstr": None, "fit": None}
    # 紀錄裡的距離就是之後閘門與表要讀的那些
    displacements = gv.pure_displacements(record, ctx.w_main)
    assert len(displacements["unet"]) == len(displacements["dit"]) == 3 and all(v > 0 for v in displacements["unet"] + displacements["dit"])
    assert gv.fd_between(record, swaps[0], cells[0]) == record["fd"][36][0] > 0

    # 一個格位的紀錄與磁碟上的集合對不上（例如集合被換掉了）：拒絕
    path = primary_dir / "results/cells" / f"{cells[5]}.json"
    path.unlink()
    write_json(path, {"cell_id": cells[5], "features": {"fd": record["fd_real"][cells[5]] * 1.01}})
    with pytest.raises(RuntimeError, match=cells[5]):
        script.run_unit(unit, ctx)
    assert not (primary_dir / "results/phase18").exists()


# --------------------------------------------------------------------------------------
# 表、F17 與 V14（`scripts/aggregate.py`、`scripts/figures.py`）
# --------------------------------------------------------------------------------------


WINDOWS_HIGH_NOISE = {"first": {"unet": 0.8, "dit": 0.9}, "last": {"unet": 0.3, "dit": 0.25}}


def _table_row(text: str, key: str) -> list[str]:
    """表上第一格是 `key` 的那一列，切成一格一格。數字用解析後的值比，不比字串：剛好落在進位邊界上的數字兩種寫法都對。"""
    line = next(line for line in text.splitlines() if line.startswith(f"| `{key}` |"))
    return [cell.strip() for cell in line.strip("|").split("|")]


def test_the_guidance_vector_table_states_the_rulers_and_the_outcomes(primary_dir) -> None:
    aggregate = load_script("aggregate")
    _write_vector_inputs(primary_dir, cross=0.9, windows=WINDOWS_HIGH_NOISE)
    summary = aggregate.vector_summary()
    reference = summary["reference"]
    assert (reference["d_unet"], reference["d_dit"]) == pytest.approx((D_UNET, D_DIT)) and reference["holds"] is True
    # 純格位：w = 1 在 0、主值在 1、w = 3 在 2；離軸量都是 0
    axis = {(row["backbone"], row["seed"], row["w"]): row for row in summary["axes"]}
    assert axis[("unet", 0, 1.0)]["position"] == pytest.approx(0.0) and axis[("unet", 0, 2.0)]["position"] == pytest.approx(1.0)
    assert axis[("dit", 2, 3.0)]["position"] == pytest.approx(2.0) and axis[("dit", 2, 3.0)]["displacement"] == pytest.approx(13.2)
    # Phase 17 的交換集合：位置與離軸量就是合成時給的；被推動的距離 = 軸長 × √(位置² + 離軸量)
    swaps = {row["item"].set_id: row for row in summary["swaps"]}
    assert len(swaps) == 24
    row = swaps["swap_unet0_dit1-ddim50-w2.0"]
    assert (row["position"], row["off_axis"]) == pytest.approx((1.6, 0.09)) and row["own"] == pytest.approx(4.0)
    assert row["displacement"] == pytest.approx(4.0 * math.sqrt(1.6**2 + 0.09))
    assert swaps["swap_dit1_unet2-ddim50-w5.0"]["own"] == pytest.approx(6.5 * 4.0)
    # 移植：對照與條件網路自己的格位重合，φ 在 ±1/3 之內；跨骨幹的 φ 是合成時給的 0.9
    assert summary["validity"] is True and summary["attribution"] == "guidance_vector" and summary["transplant_labels"] is True
    scores = {row["item"].set_id: row["score"] for row in summary["transplants"]}
    assert scores["transplant_unet0_unet1-ddim50-w2.0"] == pytest.approx((4.0 - 4.1) / 2.4)
    assert scores["transplant_dit0_dit1-ddim50-w2.0"] == pytest.approx((6.5 - 6.4) / 2.4)
    assert [scores[s.set_id] for s in gv.transplant_sets(2.0) if s.kind == "cross"] == pytest.approx([0.9] * 6)
    # 時間窗：前半 U-Net 0.8 × 4.1、DiT 0.9 × 6.5，後半 0.3 × 4.1、0.25 × 6.5
    first, last = summary["by_window"]["first"], summary["by_window"]["last"]
    assert (first["unet"], first["dit"]) == pytest.approx((0.8 * 4.1, 0.9 * 6.5)) and first["score"] == pytest.approx((5.85 - 3.28) / 2.4)
    assert last["score"] == pytest.approx((0.25 * 6.5 - 0.3 * 4.1) / 2.4) and summary["window_outcome"] == "high_noise"
    assert first["between"] == pytest.approx(3.0) and summary["window_labels"] is True

    md_path, csv_path = aggregate.write_guidance_vector_tables()
    text = md_path.read_text(encoding="utf-8")
    assert "D_U = 4.100，D_D = 6.500" in text and "前提（差超過門檻）成立" in text and "MNIST" not in text
    assert "有效性：通過。" in text and "歸因：**被推動的距離隨引導向量走**。" in text
    assert "結局：**高雜訊那一段就夠**" in text and "不對任何網路的條件化做介入" in text
    row = _table_row(text, "swap_unet0_dit1-ddim50-w2.0")
    assert row[1:4] == ["跨骨幹", "U-Net s0", "DiT s1"]
    assert [float(v) for v in row[4:]] == pytest.approx([6.51, 1.63, 1.60, 0.090], abs=0.006)
    row = _table_row(text, "transplant_unet0_dit1-ddim50-w2.0")
    assert row[1:4] == ["跨骨幹", "U-Net s0", "DiT s1"]
    # 被推動的距離、位置、離軸量、φ、到引導網路自己那一格的距離；後面四格是並列的格位指標
    assert [float(v) for v in row[4:9]] == pytest.approx([6.26, 1.565, 0.0, 0.90, 3.00], abs=0.006)
    assert row[9:] == ["30.00", "0.800", "60.00", "90.00"]
    assert "| 前半（高雜訊） | 3.28 | 5.85 | +2.57 | 1.07 | 3.00 |" in text and "| 全程 | 4.10 | 6.50 | +2.40 | 1 |" in text
    # 2 × 2：交換的那一半來自 Phase 17 的集合，移植的那一半來自這一期的；最後一欄是純模型自己
    grid = text[text.index("| 條件預測 | 交換：無條件分支 U-Net |"):].splitlines()[2:4]
    cells = {line.strip("|").split("|")[0].strip(): [float(v) for v in line.strip("|").split("|")[1:]] for line in grid}
    swap_cross = 4.1 * math.sqrt(1.6**2 + 0.09), 6.5 * math.sqrt(0.65**2 + 0.04)
    assert cells["U-Net"] == pytest.approx([4.10, swap_cross[0], 4.00, 6.26, 4.10], abs=0.006)
    assert cells["DiT"] == pytest.approx([swap_cross[1], 6.50, 4.34, 6.40, 6.50], abs=0.006)
    # 類別掃描：DiT 多出來的 2.0 拆成四份，相加等於第一欄
    assert "| 300 | 1.000e+00 | 3.000e+00 | 3.00 | 0.50 | 0.100 | 0.500 | 0.700 | 0.600 |" in text
    assert "| 300 | +2.000e+00 | +1.000e-01 | +1.000e-01 | +1.500e+00 | +3.000e-01 | 0.800 | 0.333 | 0.000 | 0.750 |" in text
    # t = 700：DiT 的權重定不出來，那一格是「—」
    assert "| 700 | 1.000e+00 | 3.000e+00 | 3.00 | 0.50 | 0.100 | 0.500 | 0.700 | — |" in text
    assert "| 300 | 15.00 | 2.50 | 1.67 | 1.25 | +1.400e+00 | +3.000e-01 | +2.000e-01 | +1.000e-01 |" in text
    assert text.count("### ") == 3 and "U-Net 自己的取樣軌跡上的點（3 個網路的軌跡，各 40 張）" in text
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {r["section"] for r in rows} == {"axis", "floor", "reference", "swap", "transplant", "grid", "window", "pixel", "sweep"}
    verdicts = {(r["section"], r["quantity"]): r["value"] for r in rows if r["quantity"] in ("valid", "attribution", "outcome")}
    assert verdicts == {("transplant", "valid"): "True", ("transplant", "attribution"): "guidance_vector", ("window", "outcome"): "high_noise"}

    record = aggregate.make_f17([])
    assert record["figure_id"] == "F17" and (primary_dir / "figures" / record["file"]).exists() and "MNIST" not in record["caption"]
    assert "F17" in aggregate.F_SERIES_IDS and aggregate.make_f17 in aggregate.F_SERIES


def test_cross_transplants_are_not_read_where_the_controls_fail(primary_dir) -> None:
    """對照離開條件網路自己的格位太遠：有效性不通過，沒有歸因；腳本看到的是同一個判斷。"""
    aggregate = load_script("aggregate")
    _write_vector_inputs(primary_dir, control=1.3, cross=None, sweeps=False)
    summary = aggregate.vector_summary()
    assert summary["validity"] is False and summary["attribution"] is None
    text = aggregate.write_guidance_vector_tables()[0].read_text(encoding="utf-8")
    assert "不通過：跨骨幹的移植不跑" in text and "歸因：**" not in text and "## 時間窗" not in text and "## 類別掃描" not in text
    script = load_script("dit_guidance")
    gate = script.current_gate(2.0)
    assert gate == script.Gate(True, False, False)
    assert {script.status(u, {}, gate) for u in script.vector_units(2.0) if u.kind == "transplant_cross"} == {"withheld"}
    assert not any(u.kind == "transplant_cross" for u in script.pending(script.vector_units(2.0), {}, gate))


def _csv_rows(directory) -> list[dict]:  # noqa: ANN001
    with (directory / "results/tables/guidance_vector.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_labels_are_dropped_when_most_sets_leave_the_axis(primary_dir) -> None:
    """超過一半的集合離軸：量尺的前提不成立，位移、位置、離軸量照列，φ、ψ 與由它們讀出來的標籤都不寫——表與 csv 都一樣。

    兩組對照在軸上而且通過有效性，所以標籤不出現只可能是離軸規則造成的，不是因為對照沒過。
    """
    aggregate = load_script("aggregate")
    _write_vector_inputs(primary_dir, cross=0.9, off_axis=0.4, windows=WINDOWS_HIGH_NOISE, sweeps=False)
    summary = aggregate.vector_summary()
    # 八組移植裡六組離軸、十二組時間窗全部離軸
    assert summary["validity"] is True and summary["transplant_labels"] is False and summary["window_labels"] is False
    assert [row["score"] for row in summary["transplants"] if row["item"].kind == "cross"] == pytest.approx([0.9] * 6)
    text = aggregate.write_guidance_vector_tables()[0].read_text(encoding="utf-8")
    assert "有效性：通過。" in text and text.count("超過一半的集合離軸") == 2 and "歸因：**" not in text and "結局：**" not in text
    # 數字還在：被推動的距離、位置與離軸量照列；φ 那一格是「—」，連對照的也是
    for item in gv.transplant_sets(2.0):
        row = _table_row(text, item.set_id)
        assert float(row[4]) > 0 and row[7] == "—"
        assert float(row[6]) == pytest.approx(0.0 if item.kind == "control" else 0.4, abs=0.0006)
    window = next(line for line in text.splitlines() if line.startswith("| 前半（高雜訊） |"))
    cells = [cell.strip() for cell in window.strip("|").split("|")]
    assert float(cells[1]) > 0 and float(cells[2]) > 0 and cells[4] == "—"
    rows = _csv_rows(primary_dir)
    assert {r["value"] for r in rows if r["quantity"] in ("attribution", "outcome", "score")} == {""}
    assert len([r for r in rows if r["quantity"] == "score"]) == 8 + 2
    # 有效性是對照自己的事，照寫
    assert [r["value"] for r in rows if r["quantity"] == "valid"] == ["True"]
    assert all(r["value"] for r in rows if r["section"] == "transplant" and r["quantity"] in ("displacement", "position", "off_axis"))


def test_labels_stay_when_exactly_half_the_sets_leave_the_axis(primary_dir) -> None:
    """「超過一半」是嚴格的多數：八組移植裡四組離軸，標籤照樣套用——而有集合離軸時，歸因就是「介於兩者或離軸」。"""
    aggregate = load_script("aggregate")
    _write_vector_inputs(primary_dir, cross=0.9, windows=WINDOWS_HIGH_NOISE, sweeps=False)
    root = primary_dir / "results/phase18/guidance_vector/sets"
    off = [item for item in gv.transplant_sets(2.0) if item.kind == "cross"][:4]
    for item in off:
        (root / f"{item.set_id}.json").unlink()
        write_json(root / f"{item.set_id}.json", _set_record(item, LENGTHS[item.base][item.base_seed], 1.2, 0.4))
    summary = aggregate.vector_summary()
    assert summary["transplant_labels"] is True and summary["attribution"] == "between"
    text = aggregate.write_guidance_vector_tables()[0].read_text(encoding="utf-8")
    assert "歸因：**介於兩者或離軸，照數字報告**。" in text and "超過一半的集合離軸" not in text
    assert _table_row(text, off[0].set_id)[7] != "—"
    rows = _csv_rows(primary_dir)
    assert all(r["value"] for r in rows if r["section"] == "transplant" and r["quantity"] == "score")
    assert [r["value"] for r in rows if r["quantity"] == "attribution"] == ["between"]


def test_a_set_with_non_finite_values_is_not_read_as_missing(primary_dir) -> None:
    """含非有限值的集合量不出位移。對照是這樣就不通過；跨骨幹的或時間窗的是這樣就不判讀——不是「還沒有齊」，那句話等不到補齊。"""
    aggregate = load_script("aggregate")
    _write_vector_inputs(primary_dir, cross=0.9, windows=WINDOWS_HIGH_NOISE, sweeps=False)
    root = primary_dir / "results/phase18/guidance_vector/sets"

    def rewrite(item: gv.GuidedSet, position: float, valid: bool) -> None:
        (root / f"{item.set_id}.json").unlink()
        write_json(root / f"{item.set_id}.json", _set_record(item, LENGTHS[item.base][item.base_seed], position, valid=valid))

    cross = next(item for item in gv.transplant_sets(2.0) if item.kind == "cross")
    window = gv.window_sets(2.0)[0]
    rewrite(cross, 1.5, False)
    rewrite(window, 0.8, False)
    summary = aggregate.vector_summary()
    assert summary["validity"] is True and summary["attribution"] == "invalid" and summary["window_outcome"] == "invalid"
    assert summary["transplant_invalid"] == [cross.set_id] and summary["window_invalid"] == [window.set_id]
    text = aggregate.write_guidance_vector_tables()[0].read_text(encoding="utf-8")
    assert "歸因：**不判讀：有跨骨幹的集合含非有限值（valid = false）**。" in text
    assert "結局：**不判讀：有時間窗的集合含非有限值（valid = false）**" in text
    assert f"量不出位移：`{cross.set_id}`。" in text and "還沒有齊" not in text
    # 那一組的 φ 不寫；那個窗、那個骨幹的平均也不寫
    assert _table_row(text, cross.set_id)[7] == "—"
    assert summary["by_window"][window.window][window.base] is None and summary["by_window"][window.window]["score"] is None

    # 對照含非有限值：有效性不通過，腳本看到的是同一個判斷
    control = next(item for item in gv.transplant_sets(2.0) if item.kind == "control")
    rewrite(control, 1.0, False)
    summary = aggregate.vector_summary()
    assert summary["validity"] is False and summary["attribution"] is None
    assert load_script("dit_guidance").current_gate(2.0).transplant is False


def test_the_swap_table_gains_one_section_and_is_otherwise_unchanged(primary_dir) -> None:
    """`dit_guidance.md` 多一節；沒有 Phase 18 的紀錄時與原來逐位元相同，它的 csv 始終不變。"""
    aggregate = load_script("aggregate")
    _write_guidance_inputs(primary_dir, control_shift=0.1, cross={"unet": 0.8, "dit": -0.75})
    cells = aggregate.load_cells()
    md_path, csv_path = aggregate.write_dit_guidance_tables(cells)
    before_md, before_csv = md_path.read_bytes(), csv_path.read_bytes()
    assert "引導軸" not in before_md.decode("utf-8")

    _write_vector_inputs(primary_dir, cross=0.9, windows=WINDOWS_HIGH_NOISE)
    aggregate.write_dit_guidance_tables(cells)
    text = md_path.read_text(encoding="utf-8")
    assert "## 交換集合在引導軸上的位置（Phase 18 的補記" in text
    row = _table_row(text[text.index("## 交換集合在引導軸上的位置"):], "swap_dit0_unet1-ddim50-w2.0")
    assert row[1:4] == ["跨骨幹", "DiT s0", "U-Net s1"]
    # 軸長 6.4、位置 0.65、離軸量 0.04：被推動的距離 6.4 × √(0.65² + 0.04)
    assert [float(v) for v in row[4:]] == pytest.approx([6.4 * math.sqrt(0.4625), math.sqrt(0.4625), 0.65, 0.040], abs=0.006)
    # 歸因那一行原樣留著，新的一節排在交換的各節之後、分支紀錄之前
    assert text.count("歸因：**差距在無條件分支**") == 2
    assert text.index("## DiT 的格位相當於 U-Net 的哪個 w") < text.index("## 交換集合在引導軸上的位置") < text.index("## 分支紀錄")
    added = [line for line in text.splitlines() if line not in before_md.decode("utf-8").splitlines()]
    assert all("swap_" in line or "引導軸" in line or line.startswith("**") or line.startswith("| 集合") or set(line) <= set("|-")
               for line in added)
    assert csv_path.read_bytes() == before_csv

    import shutil
    shutil.rmtree(primary_dir / "results/phase18")
    aggregate.write_dit_guidance_tables(cells)
    assert md_path.read_bytes() == before_md and csv_path.read_bytes() == before_csv


def test_the_guidance_vector_outputs_exist_only_in_the_primary_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    aggregate = load_script("aggregate")
    assert aggregate.write_guidance_vector_tables() == () and aggregate.make_f17([]) is None
    assert not (tmp_path / "results").exists() and not (tmp_path / "figures").exists()


def test_the_table_is_not_written_before_any_record_exists(primary_dir) -> None:
    aggregate = load_script("aggregate")
    assert aggregate.vector_summary() is None and aggregate.write_guidance_vector_tables() == () and aggregate.make_f17([]) is None
    assert aggregate.swap_ruler_section() == []
    # 只有類別掃描的紀錄：只寫那一節
    write_json(primary_dir / "results/phase18/guidance_vector/sweeps/real.json", _sweep_record("real"))
    text = aggregate.write_guidance_vector_tables()[0].read_text(encoding="utf-8")
    assert "## 類別掃描" in text and "## 移植" not in text and "## 兩個純模型的引導軸" not in text


def test_v14_is_a_primary_only_figure_built_from_stored_sets(primary_dir) -> None:
    from genlab.generate import save_generated

    figures = load_script("figures")
    profile = get_profile(False)
    assert "V14" in figures.figure_ids(None) and figures.figure_ids("V14") == ["V14"]
    assert figures.make_v14(profile, torch.device("cpu"), False) == []

    generator = torch.Generator().manual_seed(5)

    def store(name: str, root=None) -> None:  # noqa: ANN001
        images = torch.randint(0, 256, (10, *profile.data.image_shape), generator=generator, dtype=torch.uint8)
        kwargs = {} if root is None else {"root": root}
        save_generated(name, images, torch.arange(10), metadata={}, generation={}, **kwargs)

    for backbone in gb.BACKBONES:
        for w in (1.0, 2.0):
            store(gb.pure_cell_id(backbone, 0, w))
    # 只有純格位：沒有 Phase 18 的集合可比，不畫
    assert figures.make_v14(profile, torch.device("cpu"), False) == []
    root = primary_dir / "generated/phase18"
    seed0 = [s for s in gv.transplant_sets(2.0) + gv.window_sets(2.0) if s.base_seed == 0]
    assert len(seed0) == 8
    for item in seed0:
        if item.kind != "cross":
            store(item.set_id, root)
    records = figures.make_v14(profile, torch.device("cpu"), False)
    # 跨骨幹的移植沒有跑：每個骨幹五欄（兩個純格位、對照、兩個時間窗）
    assert len(records) == 1 and records[0]["figure_id"] == "V14" and len(records[0]["inputs"]) == 10
    for item in seed0:
        if item.kind == "cross":
            store(item.set_id, root)
    record = figures.make_v14(profile, torch.device("cpu"), False)[0]
    assert len(record["inputs"]) == 12 and (primary_dir / "figures" / record["file"]).exists() and record["file"] == "guidance_transplant.png"
    assert record["sampler"] == "ddim50" and "MNIST" not in record["caption"]
