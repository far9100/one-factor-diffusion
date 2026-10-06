# Phase 18 的 A：新取樣器的實作檢核（plan.md §4.9 的 Phase 18 段）。
"""檢核本身也要有已知答案。

三條判準是針對 Phase 17 的 Heun 那一類缺陷訂的：終點留下一份初始雜訊。那種樣本的「誤差」可以很小，
所以判準量的是誤差的樣子——高頻能量、初始雜訊的係數——而不只是大小。這裡把「留下 5 % 的初始雜訊」造出來，
確認兩條判準各自抓得到它；界線上的行為寫死；要檢的情形由矩陣推出來，不另外抄一份步數。
"""

from __future__ import annotations

import pytest
import torch

from conftest import load_script
from genlab.config import cifar10_primary_profile
from genlab.diffusion.schedule import NoiseSchedule
from genlab.eval import sampler_check as sc
from genlab.matrix import build_cifar10_primary_matrix
from genlab.utils import write_json
from test_dit_guidance import _tiny_networks
from test_phase16_grids import primary_dir  # noqa: F401  (fixture)


def test_the_cases_are_every_step_count_of_the_new_cells_at_both_w() -> None:
    """§4.9：「這些格位用到的每一個步數、兩個 w」。步數讀矩陣，所以矩陣改了檢核跟著改。"""
    evaluation = cifar10_primary_profile().evaluation
    cells = build_cifar10_primary_matrix(evaluation)
    cases = sc.cases(cells, (1.0, evaluation.w_main))
    assert [case.name for case in cases] == [
        "ddimmid5-w1", "ddimmid5-w2", "ddimmid10-w1", "ddimmid10-w2", "ddimmid25-w1", "ddimmid25-w2", "ddimmid50-w1", "ddimmid50-w2",
        "ddimflow10-w1", "ddimflow10-w2", "ddimflow20-w1", "ddimflow20-w2",
        "midflow5-w1", "midflow5-w2", "midflow10-w1", "midflow10-w2",
    ]
    # 每一個有格位的 (取樣器, 步數) 都在裡面
    in_matrix = {(cell.sampler, cell.steps) for cell in cells if cell.sampler in sc.CHECKED_SAMPLERS}
    assert {(case.sampler, case.steps) for case in cases} == in_matrix and len(in_matrix) == 8
    # 一階的對照：同一組格點、同樣的呼叫次數
    assert sc.partner(sc.Case("ddimmid", 25, 2.0)) == sc.Case("ddim", 50, 2.0)
    assert sc.partner(sc.Case("midflow", 5, 1.0)) == sc.Case("ddimflow", 10, 1.0)
    assert sc.partner(sc.Case("ddimflow", 10, 2.0)) is None
    for case in cases:
        first = sc.partner(case)
        if first is not None:
            assert _nfe(first) == _nfe(case)
    assert sc.reference(2.0) == sc.Case("ddimmid", 100, 2.0) and (sc.NEIGHBOUR_BOUND, sc.NOISE_BOUND, sc.IMAGES_PER_CLASS) == (1.02, 0.01, 25)


def _nfe(case: sc.Case) -> int:
    from genlab.matrix import Cell

    return Cell(sc.MODEL, case.sampler, case.steps, case.w, 0).nfe


def test_the_three_measurements_have_known_answers() -> None:
    generator = torch.Generator().manual_seed(0)
    solution = torch.randn(8, 3, 16, 16, generator=generator)
    noise = torch.randn(8, 3, 16, 16, generator=generator)
    # 留下 5 % 的初始雜訊：係數就是 0.05，誤差是 0.05 × 雜訊的均方根，高頻能量上升
    left = solution + 0.05 * noise
    assert sc.noise_coefficient(left, solution, noise) == pytest.approx(0.05, abs=1e-6)
    assert sc.rms_difference(left, solution) == pytest.approx(0.05 * float(noise.pow(2).mean().sqrt()), rel=1e-5)
    assert sc.noise_coefficient(solution, solution, noise) == 0.0 and sc.rms_difference(solution, solution) == 0.0
    # 拿掉太多（過度去噪）：係數是負的，這條判準不擋
    assert sc.noise_coefficient(solution - 0.05 * noise, solution, noise) == pytest.approx(-0.05, abs=1e-6)
    # 與初始雜訊無關的誤差：係數接近 0，但誤差不是
    other = torch.randn(8, 3, 16, 16, generator=generator)
    assert abs(sc.noise_coefficient(solution + 0.05 * other, solution, noise)) < 0.01
    assert sc.rms_difference(solution + 0.05 * other, solution) > 0.04

    # 相鄰像素差：常數影像是 0；逐像素的棋盤（±0.5）每一對相鄰像素都差 1，均方根就是 1
    assert sc.neighbour_rms(torch.full((2, 3, 8, 8), 0.3)) == 0.0
    rows = torch.arange(8).view(8, 1)
    cols = torch.arange(8).view(1, 8)
    board = (((rows + cols) % 2).float() * 2.0 - 1.0).expand(2, 3, 8, 8) * 0.5
    assert sc.neighbour_rms(board) == pytest.approx(1.0)
    # 只有橫向有變化的條紋：一半的相鄰對差 1、一半差 0
    stripes = ((cols % 2).float() - 0.5).expand(2, 3, 8, 8)
    assert sc.neighbour_rms(stripes) == pytest.approx(0.5**0.5)
    # 白雜訊疊上去，高頻能量一定上升——留下雜訊的樣本會被第一條判準看到
    smooth = torch.nn.functional.avg_pool2d(solution, 4).repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)
    assert sc.neighbour_rms(smooth + 0.3 * noise) > 1.02 * sc.neighbour_rms(smooth)


def test_the_verdict_on_its_boundaries() -> None:
    """界線上算通過（不高於）；二階的誤差要嚴格低於一階；一階的取樣器沒有第三條。"""
    passed = sc.verdict(1.02, 1.0, 0.01, 0.10, 0.11)
    assert passed == {"neighbour": True, "noise": True, "order": True, "passed": True}
    assert sc.verdict(1.0201, 1.0, 0.0, 0.10, 0.11) == {"neighbour": False, "noise": True, "order": True, "passed": False}
    assert sc.verdict(0.9, 1.0, 0.0101, 0.10, 0.11) == {"neighbour": True, "noise": False, "order": True, "passed": False}
    assert sc.verdict(0.9, 1.0, 0.0, 0.11, 0.11) == {"neighbour": True, "noise": True, "order": False, "passed": False}
    assert sc.verdict(0.9, 1.0, -0.2, 0.50, None) == {"neighbour": True, "noise": True, "order": None, "passed": True}
    # 發散的樣本：任何比較都是 False，不會被當成通過
    assert sc.verdict(float("nan"), 1.0, float("nan"), float("nan"), 0.1)["passed"] is False


def test_the_check_runs_through_the_registry_samplers() -> None:
    """用小網路走一遍：每個情形的初始雜訊相同、參考解自己與自己比是零、同一個種子重跑逐位元相同。"""
    script = load_script("sampler_check")
    unet, _, profile = _tiny_networks()
    schedule = NoiseSchedule(profile.schedule, device="cpu")
    cases = [sc.Case("ddimmid", 5, 2.0), sc.Case("ddimflow", 10, 2.0), sc.Case("midflow", 5, 2.0), sc.Case("ddimmid", 20, 2.0),
             sc.Case("ddimmid", 5, 1.0)]
    record = script.run_check(unet, schedule, profile.data.image_shape, cases, 20, 2, 123, "cpu")
    assert record["images"] == 20 and record["reference"] == {"sampler": "ddimmid", "steps": 20} and len(record["cases"]) == 5
    assert record["bounds"] == {"neighbour_ratio": 1.02, "noise_coefficient": 0.01} and record["model"] == "ddpm_unet_pixel"
    rows = {(row["sampler"], row["steps"], row["w"]): row for row in record["cases"]}
    assert all(row["finite"] for row in rows.values())
    # 二階的有一階的對照，呼叫次數相同；一階的沒有
    assert rows[("ddimmid", 5, 2.0)]["first_order"]["sampler"] == "ddim" and rows[("ddimmid", 5, 2.0)]["first_order"]["steps"] == 10
    assert rows[("midflow", 5, 2.0)]["first_order"] == {"sampler": "ddimflow", "steps": 10,
                                                         "rms_difference": rows[("ddimflow", 10, 2.0)]["rms_difference"]}
    assert rows[("ddimflow", 10, 2.0)]["first_order"] is None and rows[("ddimflow", 10, 2.0)]["order"] is None
    assert rows[("ddimmid", 5, 2.0)]["nfe"] == 20 and rows[("ddimmid", 5, 1.0)]["nfe"] == 10
    # 參考解自己：比值 1、係數 0、誤差 0
    own = rows[("ddimmid", 20, 2.0)]
    assert own["neighbour_ratio"] == 1.0 and own["noise_coefficient"] == 0.0 and own["rms_difference"] == 0.0
    assert own["neighbour"] and own["noise"] and own["order"]
    # 其他情形與參考解不同：同一批初始雜訊、不同的取樣器
    assert rows[("ddimmid", 5, 2.0)]["rms_difference"] > 0 and rows[("ddimmid", 5, 1.0)]["rms_difference"] > 0
    assert record["passed"] == all(row["passed"] for row in record["cases"])
    again = script.run_check(unet, schedule, profile.data.image_shape, cases, 20, 2, 123, "cpu")
    assert again == record
    assert script.run_check(unet, schedule, profile.data.image_shape, cases, 20, 2, 124, "cpu")["cases"] != record["cases"]


def test_every_case_starts_from_the_same_noise() -> None:
    """`run_check` 自己抽的初始雜訊，就是取樣器抽到的那一個：不然「初始雜訊的係數」量的是別的東西。"""
    script = load_script("sampler_check")
    _, _, profile = _tiny_networks()
    schedule = NoiseSchedule(profile.schedule, device="cpu")

    class Echo:
        """回傳零的假模型：ε 預測是 0 時，DDIM 的每一步只把狀態除以 √ᾱ 的比，最後的樣本正比於初始雜訊。"""

        null_label_index = 10

        def __call__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.zeros_like(x)

    labels = torch.arange(10)
    shape = (10, *profile.data.image_shape)
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(5), dtype=torch.float32)
    for case in (sc.Case("ddim", 10, 1.0), sc.Case("ddimmid", 5, 1.0), sc.Case("ddimflow", 10, 1.0), sc.Case("midflow", 5, 1.0)):
        images = script.sample(case, Echo(), schedule, shape, labels, 5, "cpu")
        # 樣本與那份雜訊逐像素成正比
        scale = float((images * noise).sum() / (noise * noise).sum())
        assert scale > 0 and torch.allclose(images, scale * noise, rtol=1e-4, atol=1e-5)


def test_the_script_refuses_to_overwrite_its_record(primary_dir, monkeypatch) -> None:  # noqa: F811
    script = load_script("sampler_check")
    monkeypatch.setattr("sys.argv", ["sampler_check.py"])
    # 已經有紀錄：在載入任何東西之前就拒絕
    write_json(primary_dir / "results/phase18/sampler_check.json", {"passed": True})
    with pytest.raises(SystemExit) as raised:
        script.main()
    assert "已存在" in str(raised.value)
    assert script.RECORD.as_posix() == "results/phase18/sampler_check.json"


def test_the_script_refuses_outside_the_primary_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["sampler_check.py"])
    with pytest.raises(SystemExit) as raised:
        load_script("sampler_check").main()
    assert "runs/cifar10_primary" in str(raised.value)


def test_the_printed_rows_mark_a_failing_case(capsys) -> None:
    script = load_script("sampler_check")
    row = {"sampler": "ddimmid", "steps": 5, "w": 2.0, "nfe": 20, "finite": True, "neighbour_rms": 0.30, "reference_neighbour_rms": 0.27,
           "neighbour_ratio": 0.30 / 0.27, "noise_coefficient": 0.03, "rms_difference": 0.09,
           "first_order": {"sampler": "ddim", "steps": 10, "rms_difference": 0.12},
           **sc.verdict(0.30, 0.27, 0.03, 0.09, 0.12)}
    script.print_rows({"cases": [row]})
    out = capsys.readouterr().out
    assert "ddimmid5 w=2" in out and "不過／不過／過" in out and "不通過" in out
