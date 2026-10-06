# Phase 17 的 C：DiT 的引導分支診斷（plan.md §4.7 第 9 項 (c)、§4.8）。
"""這支測試守的是「診斷本身不會騙人」。

分支交換把兩個網路拼成一個模型，內積紀錄把 12 個預測壓成一個矩陣，判讀規則把幾個 λ 變成一句話。三者任何一處寫錯，
得到的都不是例外，而是一個看起來合理的結論。所以每一層都有已知答案：兩個分支是同一個網路時交換就是那個網路；
由內積矩陣算出來的引導向量大小等於直接相減再平方；規則在邊界上的行為寫死。
"""

from __future__ import annotations

import csv
import math

import pytest
import torch

from conftest import load_script
from genlab.config import smoke_profile
from genlab.diffusion.cfg import BranchSwap, guided_prediction
from genlab.diffusion.ddim import ddim_sample, ddim_timesteps
from genlab.diffusion.schedule import NoiseSchedule
from genlab.eval import guidance_branches as gb
from genlab.nn.dit import DiT
from genlab.nn.unet import UNet
from test_phase16_grids import primary_dir  # noqa: F401  (fixture)


class _Constant:
    """回傳常數的假模型，記下它看到的列數與標籤。"""

    null_label_index = 10

    def __init__(self, value: float) -> None:
        self.value = value
        self.rows = 0
        self.labels: list[int] = []

    def __call__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.rows += x.shape[0]
        self.labels += [int(v) for v in y]
        return torch.full_like(x, self.value)


def _tiny_networks() -> tuple[UNet, DiT, object]:
    """冒煙設定的兩個骨幹；新建的網路輸出層是零，擾動一下才有東西可比。"""
    profile = smoke_profile()
    torch.manual_seed(0)
    nets = (UNet(profile.unet).eval(), DiT(profile.dit).eval())
    with torch.no_grad():
        for net in nets:
            for parameter in net.parameters():
                parameter.add_(0.02 * torch.randn_like(parameter))
    return nets[0], nets[1], profile


def test_branch_swap_routes_rows_by_the_null_label() -> None:
    """guided = b + w·(a − b)，a 是條件網路的輸出、b 是無條件網路的；每個網路只看到屬於它的那一半。"""
    cond, uncond = _Constant(3.0), _Constant(1.0)
    x, y = torch.zeros(4, 1, 2, 2), torch.tensor([0, 1, 2, 3])
    t = torch.zeros(4, dtype=torch.int64)
    out = guided_prediction(BranchSwap(cond, uncond), x, t, y, 5.0)
    assert torch.allclose(out, torch.full_like(x, 1.0 + 5.0 * (3.0 - 1.0)))
    assert cond.rows == 4 and uncond.rows == 4
    assert set(cond.labels) == {0, 1, 2, 3} and set(uncond.labels) == {10}
    # w = 1 只有條件前向，無條件的網路一次都不會被呼叫
    cond, uncond = _Constant(3.0), _Constant(1.0)
    assert torch.allclose(guided_prediction(BranchSwap(cond, uncond), x, t, y, 1.0), torch.full_like(x, 3.0))
    assert uncond.rows == 0
    other = _Constant(0.0)
    other.null_label_index = 7
    with pytest.raises(ValueError):
        BranchSwap(cond, other)


def test_branch_swap_of_one_network_with_itself_is_that_network() -> None:
    """兩個分支是同一個網路時，整段 DDIM 取樣與直接用那個網路相同；換成兩個網路就不同。"""
    unet, dit, profile = _tiny_networks()
    schedule = NoiseSchedule(profile.schedule, device="cpu")
    shape, labels = (6, *profile.data.image_shape), torch.arange(6) % 10

    def sample(model):  # noqa: ANN001, ANN202
        return ddim_sample(model, schedule, shape, labels, steps=5, w=2.0, generator=torch.Generator().manual_seed(4), device="cpu")

    # 沒訓練過的網路取樣出來的數值很大，所以用相對容差：兩條路徑只差在一批算完或分兩半算的浮點捨入
    for net in (unet, dit):
        assert torch.allclose(sample(BranchSwap(net, net)), sample(net), rtol=1e-4, atol=1e-3)
    mixed = sample(BranchSwap(unet, dit))
    assert not torch.allclose(mixed, sample(unet), rtol=1e-2, atol=1e-3)
    assert not torch.allclose(mixed, sample(dit), rtol=1e-2, atol=1e-3)
    # 單步的代數：交換 = 條件那一邊的純模型 + (w − 1)·(它自己的無條件預測 − 另一邊的無條件預測)
    x = torch.randn(shape)
    t = torch.full((6,), 20, dtype=torch.int64)
    null = torch.full_like(labels, unet.null_label_index)
    with torch.no_grad():
        swapped = guided_prediction(BranchSwap(unet, dit), x, t, labels, 5.0)
        expected = guided_prediction(unet, x, t, labels, 5.0) + 4.0 * (unet(x, t, null) - dit(x, t, null))
    assert torch.allclose(swapped, expected, rtol=1e-4, atol=1e-4)


def test_the_set_list_is_twelve_controls_then_twelve_cross_sets() -> None:
    sets = gb.swap_sets()
    assert len(sets) == 24 and len({s.set_id for s in sets}) == 24
    assert [s.kind for s in sets] == ["control"] * 12 + ["cross"] * 12
    assert sets[0].set_id == "swap_unet0_unet1-ddim50-w2.0" and sets[-1].set_id == "swap_dit2_unet0-ddim50-w5.0"
    for item in sets:
        assert item.uncond_seed == (item.cond_seed + 1) % 3  # 每一組的兩個分支都來自不同種子的網路
        assert (item.cond == item.uncond) == (item.kind == "control")
        assert item.reference_cell == f"{item.cond_model}-ddim50-w{item.w:.1f}-s{item.cond_seed}"
        assert item.start == (0.0 if item.cond == "unet" else 1.0)
    from genlab.matrix import gen_seed, tstr_seed

    first = sets[0]
    # 初始雜訊用條件網路的種子：這一組與它的純格位逐張配對；TSTR 的種子由集合的 id 導出
    assert first.gen_seed == gen_seed("ddpm_unet_pixel", 0) and first.tstr_seed == tstr_seed(first.set_id)
    assert gb.swap_sets(seeds=(0,))[0].uncond_seed == 0  # 冒煙只有一個種子：自己配自己
    assert gb.branch_labels()[:4] == ["unet0:cond", "unet0:uncond", "unet1:cond", "unet1:uncond"] and len(gb.branch_labels()) == 12


def test_the_gram_record_gives_back_differences_and_guidance_vectors() -> None:
    """‖a − b‖² 與兩個引導向量的內積都由矩陣算得回來（每維平均、對影像平均）。"""
    generator = torch.Generator().manual_seed(1)
    labels = ["p:cond", "p:uncond", "q:cond", "q:uncond"]
    batches = [[torch.randn(5, 3, 4, 4, generator=generator) for _ in labels] for _ in range(3)]
    accumulator = gb.GramAccumulator(labels)
    for vectors in batches:
        accumulator.add(vectors)
    gram = accumulator.matrix()
    stacked = [torch.cat([batch[i] for batch in batches]).double() for i in range(4)]

    def mean_inner(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a * b).flatten(1).mean(dim=1).mean())

    assert accumulator.images == 15
    for i in range(4):
        for j in range(4):
            assert gram[i][j] == pytest.approx(mean_inner(stacked[i], stacked[j]), rel=1e-9, abs=1e-12)
    assert gb.difference_power(gram, labels, "p:cond", "p:uncond") == pytest.approx(
        mean_inner(stacked[0] - stacked[1], stacked[0] - stacked[1]))
    assert gb.guidance_inner(gram, labels, ("p:cond", "p:uncond"), ("q:cond", "q:uncond")) == pytest.approx(
        mean_inner(stacked[0] - stacked[1], stacked[2] - stacked[3]))
    assert gb.guidance_inner(gram, labels, ("p:cond", "q:uncond"), ("p:cond", "q:uncond")) == pytest.approx(
        gb.difference_power(gram, labels, "p:cond", "q:uncond"))
    with pytest.raises(ValueError):
        accumulator.add(batches[0][:3])
    with pytest.raises(ValueError):
        gb.GramAccumulator(labels).matrix()


def test_the_reading_rules_have_the_stated_bounds() -> None:
    assert gb.leverage(2.0) == pytest.approx(1 / 3) and gb.leverage(5.0) == pytest.approx(4 / 9)
    # λ：以條件網路的純格位為起點，以兩個純模型的差為單位
    assert gb.placement(2.5, 2.0, 2.0, 3.0, 0.0) == pytest.approx(0.5)
    assert gb.placement(2.9, 3.1, 2.0, 3.0, 1.0) == pytest.approx(0.8)
    assert gb.placement(1.0, 1.0, 2.0, 2.0, 0.0) is None
    # 有效性：兩個骨幹的對照都要留在自己那一端的 1/3 以內
    assert gb.controls_valid({"unet": [0.1, 0.2, 0.3], "dit": [0.9, 1.0, 1.2]}) is True
    assert gb.controls_valid({"unet": [0.5, 0.4, 0.3], "dit": [1.0, 1.0, 1.0]}) is False
    assert gb.controls_valid({"unet": [0.0, 0.0, 0.0], "dit": [0.5, 0.6, 0.7]}) is False
    assert gb.controls_valid({"unet": [0.0]}) is None and gb.controls_valid({"unet": [0.0], "dit": []}) is None
    # 歸因：無條件分支的界線是 2/3 與 1/3；條件分支的界線是槓桿的一半（w = 2 時 1/6 與 5/6）
    assert gb.attribution([0.8, 0.7, 0.9], [0.2, 0.3, 0.1], 2.0) == "unconditional"
    assert gb.attribution([0.8, 0.7, 0.6], [0.2, 0.3, 0.1], 2.0) == "inseparable"  # 平均過了，但有一組沒過
    assert gb.attribution([0.1, 0.1, 0.15], [0.9, 0.95, 0.85], 2.0) == "conditional"
    # 兩個分支差得一樣多時（X₁ = 1/3、X₂ = 2/3）不能判成「條件分支」——這正是收緊那一條的原因
    assert gb.attribution([1 / 3] * 3, [2 / 3] * 3, 2.0) == "inseparable"
    assert gb.attribution([0.2, 0.2, 0.2], [0.8, 0.8, 0.8], 5.0) == "conditional"  # w = 5 的界線是 2/9 與 7/9
    assert gb.attribution([0.2, 0.2, 0.2], [0.8, 0.8, 0.8], 2.0) == "inseparable"
    assert gb.attribution([], [0.5], 2.0) == "undetermined"
    assert gb.nearest_timesteps(list(ddim_timesteps(1000, 50))) == [897, 795, 693, 591, 510, 408, 306, 204, 102]
    assert len(gb.nearest_timesteps(list(ddim_timesteps(50, 50)))) == 1  # 冒煙的 T 很小，目標都落在同一步


def _records(control: dict[str, float], cross: dict[str, float], *, w: float = 2.0) -> tuple[dict, dict]:
    """合成的格位與交換紀錄。純 U-Net 的 ln FD 是 2、純 DiT 是 3；每一組的 ln FD = 起點 + 指定的位移。"""
    cells, records = {}, {}
    for backbone, level in (("unet", 2.0), ("dit", 3.0)):
        for seed in range(3):
            cells[gb.pure_cell_id(backbone, seed, w)] = {"features": {"fd": math.exp(level)}}
    for item in gb.swap_sets(ws=(w,)):
        shift = (control if item.kind == "control" else cross).get(item.cond)
        if shift is not None:
            base = 2.0 if item.cond == "unet" else 3.0
            records[item.set_id] = {"features": {"fd": math.exp(base + shift)}}
    return cells, records


def test_validity_and_lambdas_come_from_the_records() -> None:
    dit_guidance = load_script("dit_guidance")
    sets = gb.swap_sets(ws=(2.0,))
    cells, records = _records({"unet": 0.1, "dit": -0.2}, {"unet": 0.7, "dit": -0.8})
    lambdas = gb.set_lambdas(sets, records, cells, dit_guidance.log_fd)
    assert len(lambdas) == 12
    assert lambdas["swap_unet0_unet1-ddim50-w2.0"] == pytest.approx(0.1) and lambdas["swap_dit0_dit1-ddim50-w2.0"] == pytest.approx(0.8)
    assert lambdas["swap_unet0_dit1-ddim50-w2.0"] == pytest.approx(0.7) and lambdas["swap_dit0_unet1-ddim50-w2.0"] == pytest.approx(0.2)
    assert gb.validity_by_w(sets, lambdas) == {2.0: True}
    x1 = [lambdas[s.set_id] for s in sets if s.kind == "cross" and s.cond == "unet"]
    x2 = [lambdas[s.set_id] for s in sets if s.kind == "cross" and s.cond == "dit"]
    assert gb.attribution(x1, x2, 2.0) == "unconditional"
    # 對照離開純模型半個差距：無效；對照沒有齊：未定；純格位不齊：沒有 λ
    cells, records = _records({"unet": 0.5, "dit": 0.0}, {})
    assert gb.validity_by_w(sets, gb.set_lambdas(sets, records, cells, dit_guidance.log_fd)) == {2.0: False}
    cells, records = _records({"unet": 0.0}, {})
    assert gb.validity_by_w(sets, gb.set_lambdas(sets, records, cells, dit_guidance.log_fd)) == {2.0: None}
    cells, records = _records({"unet": 0.0, "dit": 0.0}, {})
    del cells[gb.pure_cell_id("dit", 2, 2.0)]
    assert gb.set_lambdas(sets, records, cells, dit_guidance.log_fd) == {}


def test_unit_status_follows_the_validity_rule(tmp_path, monkeypatch) -> None:
    """有紀錄的是 done；跨骨幹的集合在對照沒齊時等、對照沒通過時不跑；`--missing` 不把依規則不跑的算成缺。"""
    monkeypatch.chdir(tmp_path)
    dit_guidance = load_script("dit_guidance")
    units = dit_guidance.branch_units()
    assert [u.kind for u in units].count("trajectory") == 12 and len(units) == 1 + 12 + 24
    assert units[0].record.as_posix() == "results/phase17/dit_guidance/branches/real.json"
    assert units[1].name == "branches-trajectory_ddpm_unet_pixel_s0_w2.0"
    cross = next(u for u in units if u.kind == "cross" and u.w == 5.0)
    control = next(u for u in units if u.kind == "control")
    assert dit_guidance.status(control, {2.0: None, 5.0: None}) == "missing"
    assert dit_guidance.status(cross, {2.0: True, 5.0: None}) == "waiting"
    assert dit_guidance.status(cross, {2.0: True, 5.0: False}) == "withheld"
    assert dit_guidance.status(cross, {2.0: False, 5.0: True}) == "missing"
    control.record.parent.mkdir(parents=True)
    control.record.write_text("{}", encoding="utf-8")
    assert dit_guidance.status(control, {2.0: None, 5.0: None}) == "done"
    assert [u.name for u in dit_guidance.pending(units, {2.0: False, 5.0: False})].count(control.name) == 0
    assert not any(u.kind == "cross" for u in dit_guidance.pending(units, {2.0: False, 5.0: None}))
    assert dit_guidance.select(units, "swap_dit*-w5.0") and all(u.name.startswith("swap_dit") for u in dit_guidance.select(units, "swap_dit*"))
    assert dit_guidance.sets_root(False).as_posix() == "generated/phase17"


def test_the_script_refuses_to_run_outside_the_primary_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["dit_guidance.py", "--list"])
    with pytest.raises(SystemExit) as raised:
        load_script("dit_guidance").main()
    assert "runs/cifar10_primary" in str(raised.value)


@pytest.mark.smoke
def test_records_and_a_swap_set_end_to_end(fake_test) -> None:
    """冒煙：兩個小網路各當一個骨幹，走一次真實影像的紀錄、一次軌跡的紀錄、生成並評分一組交換。"""
    from genlab.data import Split, from_uint8
    from genlab.eval.classifier_metrics import train_classifier
    from genlab.generate import generate_set

    dit_guidance = load_script("dit_guidance")
    unet, dit, profile = _tiny_networks()
    schedule = NoiseSchedule(profile.schedule, device="cpu")
    labels = gb.branch_labels(seeds=(0,))
    test = Split(images=fake_test.images, labels=fake_test.labels)
    subset = dit_guidance.first_per_class(test, 3)
    assert subset.images.shape[0] == 30 and sorted(set(int(v) for v in subset.labels)) == list(range(10))

    real = dit_guidance.real_record([unet, dit], labels, subset, schedule, (10, 30), 16, "cpu")
    assert real["labels"] == labels + ["noise"] and real["n_images"] == 30 and set(real["gram"]) == {"10", "30"}
    gram = torch.tensor(real["gram"]["30"], dtype=torch.float64)
    assert gram.shape == (5, 5) and torch.allclose(gram, gram.T)
    assert gram[4, 4] == pytest.approx(1.0, abs=0.1)  # 雜訊每一維的均方是 1
    assert all(gb.difference_power(real["gram"]["30"], real["labels"], name, "noise") > 0 for name in labels)
    again = dit_guidance.real_record([unet, dit], labels, subset, schedule, (10, 30), 16, "cpu")
    assert again["gram"] == real["gram"]  # 雜訊由具名的種子決定

    trajectory = dit_guidance.trajectory_record(unet, [unet, dit], labels, schedule, profile.data.image_shape, 1, 10, 2.0,
                                                "phase17|test", 8, "cpu")
    assert trajectory["n_images"] == 10 and trajectory["labels"] == labels and len(trajectory["timesteps"]) >= 1
    for matrix in trajectory["gram"].values():
        assert gb.difference_power(matrix, labels, "unet0:cond", "unet0:uncond") >= 0.0

    images, set_labels, generation = generate_set(
        dit_guidance.swap_sampler(unet, dit, schedule, 5), sample_shape=profile.data.image_shape,
        n_per_class=profile.evaluation.images_per_class, batch_size=profile.evaluation.generation_batch,
        gen_seed=3, w=2.0, device="cpu",
    )
    assert generation["nonfinite_count"] == 0
    judge, _ = train_classifier(
        Split(images=fake_test.images, labels=fake_test.labels), epochs=profile.judge.epochs, lr=profile.judge.lr,
        batch_size=profile.judge.batch_size, seed=profile.judge.seed, device="cpu",
        cosine_decay=profile.judge.cosine_decay, config=profile.classifier,
    )
    scored = dit_guidance.score_set(Split(images=from_uint8(images), labels=set_labels), judge, test, profile, 11, "cpu")
    assert set(scored) == {"tstr", "trts", "features"}
    assert scored["features"]["fd"] > 0 and "coverage" in scored["features"]["prdc"] and 0.0 <= scored["tstr"]["accuracy"] <= 1.0
    assert dit_guidance.log_fd(scored) == pytest.approx(math.log(scored["features"]["fd"]))


# --------------------------------------------------------------------------------------
# 表、F14 與 V13（`scripts/aggregate.py`、`scripts/figures.py`）
# --------------------------------------------------------------------------------------


def _write_guidance_inputs(directory, *, control_shift: float, cross: dict[str, float] | None) -> None:
    """主資料集目錄裡的合成輸入：兩個骨幹在 w 網格上的純格位、對照與（可選的）跨骨幹交換的紀錄、一份真實影像的內積紀錄。

    純 U-Net 的 ln FD 是 1 + 0.5·(w − 1)、純 DiT 再高 1；每一組的 ln FD 是它的純格位加上指定的位移。
    """
    from genlab.config import get_profile
    from genlab.utils import write_json

    def cell(cell_id: str, ln_fd: float) -> dict:
        return {"cell_id": cell_id, "valid": True, "features": {"fd": math.exp(ln_fd), "prdc": {"coverage": 0.9 - 0.1 * ln_fd}},
                "tstr": {"accuracy": 0.7 - 0.01 * ln_fd}}

    level = {"unet": 0.0, "dit": 1.0}
    for w in get_profile(False).evaluation.w_grid:
        for backbone in gb.BACKBONES:
            for seed in range(3):
                cell_id = gb.pure_cell_id(backbone, seed, w)
                write_json(directory / "results/cells" / f"{cell_id}.json", cell(cell_id, 1.0 + 0.5 * (w - 1.0) + level[backbone]))
    for item in gb.swap_sets():
        base = 1.0 + 0.5 * (item.w - 1.0) + level[item.cond]
        shift = control_shift * (1 if item.cond == "unet" else -1) if item.kind == "control" else (cross or {}).get(item.cond)
        if shift is not None:
            write_json(directory / "results/phase17/dit_guidance/swaps" / f"{item.set_id}.json",
                       {**cell(item.set_id, base + shift), "set_id": item.set_id, "kind": item.kind, "w": item.w})
    # 內積紀錄：兩個骨幹各三個種子。每個預測 = 骨幹共有的部分 + 分支的訊號 + 只屬於那個網路的雜訊；DiT 的雜訊較大。
    generator = torch.Generator().manual_seed(0)
    labels = gb.branch_labels()
    accumulator = gb.GramAccumulator(labels + [gb.NOISE_LABEL])
    signal = torch.randn(64, 48, generator=generator)
    vectors = []
    for name in labels:
        backbone, branch = name.split(":")[0][:-1], name.split(":")[1]
        own = torch.randn(64, 48, generator=generator) * (0.1 if backbone == "unet" else 0.4)
        vectors.append((signal if branch == "cond" else 0.0 * signal) + own)
    accumulator.add(vectors + [torch.randn(64, 48, generator=generator)])
    write_json(directory / "results/phase17/dit_guidance/branches/real.json",
               {"kind": "real", "labels": labels + [gb.NOISE_LABEL], "timesteps": [500], "n_images": 64,
                "gram": {"500": accumulator.matrix()}})


def test_the_guidance_table_states_validity_and_attribution(primary_dir) -> None:
    aggregate = load_script("aggregate")
    _write_guidance_inputs(primary_dir, control_shift=0.1, cross={"unet": 0.8, "dit": -0.75})
    cells = aggregate.load_cells()
    summary = aggregate.guidance_summary(cells)
    for w in (2.0, 5.0):
        info = summary["ws"][w]
        assert info["gap"] == pytest.approx(1.0) and info["valid"] is True and info["verdict"] == "unconditional"
        assert info["x1"] == pytest.approx([0.8] * 3) and info["x2"] == pytest.approx([0.25] * 3)
        assert info["penalty"]["unet"]["ln FD"] == pytest.approx(0.1) and info["penalty"]["dit"]["ln FD"] == pytest.approx(-0.1)
        assert info["leverage"] == pytest.approx(gb.leverage(w))
    # 等效 w：DiT 的 ln FD 比 U-Net 高 1，U-Net 的曲線斜率是 0.5，所以相當於 U-Net 的 w + 2；w = 8 超出曲線
    equivalents = {(r["metric"], r["w"]): r["equivalent_w"] for r in summary["equivalents"]}
    assert equivalents[("ln FD", 2.0)] == pytest.approx(4.0) and equivalents[("ln FD", 3.0)] == pytest.approx(5.0)
    assert equivalents[("ln FD", 8.0)] is None

    md_path, csv_path = aggregate.write_dit_guidance_tables(cells)
    text = md_path.read_text(encoding="utf-8")
    assert text.count("歸因：**差距在無條件分支**") == 2 and "有效性：通過" in text and "MNIST" not in text
    assert "| `swap_unet0_dit1-ddim50-w2.0` | 跨骨幹 | U-Net s0 | DiT s1 | 0.800 |" in text
    assert "## 分支紀錄：真實測試影像加噪後的點（64 張）" in text
    stats = aggregate.branch_statistics(aggregate.guidance_records("branches")["real"])[500]
    # 訊號的每維均方約 1，網路自己的雜訊 U-Net 0.01、DiT 0.16：引導向量 = 訊號 + 兩份雜訊，可重現的部分就是訊號
    assert stats["power"]["unet"] == pytest.approx(1.02, abs=0.1) and stats["power"]["dit"] == pytest.approx(1.32, abs=0.15)
    assert stats["reproducible"]["unet"] == pytest.approx(1.0, abs=0.1) and stats["reproducible"]["dit"] == pytest.approx(1.0, abs=0.15)
    assert stats["reproducible"]["dit"] / stats["power"]["dit"] < stats["reproducible"]["unet"] / stats["power"]["unet"]
    assert 0.7 < stats["agreement"] < 1.0 and ("unet", "cond") in stats["error"]
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {r["section"] for r in rows} == {"swap", "penalty", "verdict", "equivalent_w", "branches"}

    record = aggregate.make_f14(cells)
    assert record["figure_id"] == "F14" and (primary_dir / "figures" / record["file"]).exists() and "MNIST" not in record["caption"]
    assert aggregate.make_f14 in aggregate.F_SERIES


def test_cross_sets_are_not_read_where_the_controls_fail(primary_dir) -> None:
    """對照離開純模型半個差距：有效性不通過，沒有歸因；表上寫明這個 w 不跑跨骨幹的集合。"""
    aggregate = load_script("aggregate")
    _write_guidance_inputs(primary_dir, control_shift=0.5, cross=None)
    cells = aggregate.load_cells()
    summary = aggregate.guidance_summary(cells)
    assert all(info["valid"] is False and info["verdict"] is None for info in summary["ws"].values())
    text = aggregate.write_dit_guidance_tables(cells)[0].read_text(encoding="utf-8")
    assert text.count("不通過：這個 w 不跑跨骨幹的集合") == 2 and "歸因：**" not in text
    # 腳本看到的是同一個判斷：跨骨幹的集合不算缺
    dit_guidance = load_script("dit_guidance")
    validity = dit_guidance.current_validity()
    assert validity == {2.0: False, 5.0: False}
    assert {dit_guidance.status(u, validity) for u in dit_guidance.branch_units() if u.kind == "cross"} == {"withheld"}


def test_the_guidance_outputs_exist_only_in_the_primary_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    aggregate = load_script("aggregate")
    assert aggregate.write_dit_guidance_tables([]) == () and aggregate.make_f14([]) is None
    assert not (tmp_path / "results").exists()


def test_v13_is_a_primary_only_figure_and_skips_without_sets(primary_dir) -> None:
    figures = load_script("figures")
    assert "V13" in figures.figure_ids(None) and figures.figure_ids("V13") == ["V13"]
    assert figures.make_v13(smoke_profile(), torch.device("cpu"), False) == []
    assert not (primary_dir / "figures" / "branch_swap.png").exists()
