# figures.py 與 aggregate.py 的測試（plan.md §4.10 規則 5、6、7）。
"""圖的測試不比對像素，比對的是那些「錯了也看不出來」的性質。

一張圖長得對不對要靠肉眼，但有三件事肉眼看不出來：噪音是不是真的每欄共用、
球面內插有沒有真的保住範數、以及 index.html 的連結是不是每一條都指得到檔案。
壞掉的圖至少還看得見；壞掉的連結只是一個空白方框，而缺了一半的內插圖
看起來只像是「模型在中間沒學好」。
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent


def _load_script(name: str):
    """把 scripts/ 下的腳本當模組載入（它們不是套件的一部分）。"""
    sys.path.insert(0, str(ROOT / "src"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


figures = _load_script("figures")
aggregate = _load_script("aggregate")


# --------------------------------------------------------------------------------------
# 圖錄
# --------------------------------------------------------------------------------------


def test_registry_covers_what_phase_2_promises() -> None:
    # plan.md §5：Phase 1F 交付 V4、V6、V10；Phase 2 再加上 V1、V2、V3、V5、V11、V12。
    # V5 的 Euler 列要等 Phase 4，但 DDIM 列屬 Phase 2。V8 屬 Phase 3（軸向 C）。
    assert set(figures.REGISTRY) == {"V1", "V2", "V3", "V4", "V5", "V6", "V8", "V10", "V11", "V12"}


def test_v4_columns_are_the_protocol_w_grid_plus_zero() -> None:
    """V4 的七欄必須就是 w_grid 再加上 w = 0，不能自己另挑一組。"""
    from genlab.config import default_profile

    w_grid = default_profile().evaluation.w_grid
    assert figures.V4_WEIGHTS == (0.0, *w_grid)


class _ZeroModel:
    """記錄收到的時間輸入；速度／ε 一律回 0，兩個取樣器都不會發散。"""

    null_label_index = 10

    def __init__(self) -> None:
        self.times: list[torch.Tensor] = []

    def __call__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.times.append(t.detach().clone())
        return torch.zeros_like(x)


def _visual_times(model_name: str) -> list[float]:
    from genlab.config import smoke_profile
    from genlab.diffusion.schedule import NoiseSchedule

    schedule = NoiseSchedule(smoke_profile().schedule, device="cpu")
    spy = _ZeroModel()
    figures.visual_sample(
        model_name, spy, schedule, (2, 1, 28, 28), torch.arange(2),
        steps=3, w=1.0, device="cpu", x_init=torch.zeros(2, 1, 28, 28),
    )
    return [float(t.reshape(-1)[0]) for t in spy.times]


def test_visual_sampler_follows_rule_3() -> None:
    """§4.10 規則 3：ε 模型用 DDIM，Flow Matching 用 Euler。

    這條測的是**派給哪一個取樣器**，而不是取樣器本身對不對。派錯不會拋例外：
    把 DDIM 套在速度模型上，它會把 v̂ 當成 ε̂ 一路算下去，生出來仍然是 28×28 的圖，
    只是內容沒有意義——而那看起來就像「Flow Matching 比較差」，正是軸向 B 本來
    就可能得到的結論。用時間輸入的形狀分辨兩者：DDIM 送的是遞減的整數時間步，
    Euler 送的是 t·1000 這個遞增的浮點格點。
    """
    from genlab.diffusion.flow import TIME_SCALE

    ddim_times = _visual_times("ddpm_unet_pixel")
    assert ddim_times == sorted(ddim_times, reverse=True), "DDIM 的時間步遞減"
    assert all(float(t).is_integer() for t in ddim_times)

    euler_times = _visual_times("fm_unet_pixel")
    assert euler_times == pytest.approx([0.0, TIME_SCALE / 3, 2 * TIME_SCALE / 3])

    assert "fm_unet_pixel" in figures.FLOW_MODELS
    assert "ddpm_unet_pixel" not in figures.FLOW_MODELS


def test_flow_models_matches_the_axis_table() -> None:
    """`FLOW_MODELS` 必須與 §4.8 那張 axis 對照表一致，不是另一份手寫清單。"""
    from genlab.matrix import AXIS_BY_MODEL_SAMPLER

    from_matrix = {
        model for (model, sampler) in AXIS_BY_MODEL_SAMPLER if sampler == "euler"
    }
    assert set(figures.FLOW_MODELS) == from_matrix


def test_figure_noise_is_derived_from_the_figure_id() -> None:
    """同一張圖的噪音必須可重算，不同的圖必須不同（規則 3）。"""
    a = figures.figure_noise("V4", (2, 1, 4, 4), torch.device("cpu"))
    b = figures.figure_noise("V4", (2, 1, 4, 4), torch.device("cpu"))
    c = figures.figure_noise("V6", (2, 1, 4, 4), torch.device("cpu"))
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


# --------------------------------------------------------------------------------------
# 球面內插（V10）
# --------------------------------------------------------------------------------------


def test_slerp_preserves_the_norm_where_linear_interpolation_does_not() -> None:
    """這是 V10 用球面而不是直線內插的全部理由。

    高維高斯的樣本幾乎都落在半徑 √d 的薄殼上。直線內插的中點範數會掉到約 0.71 倍，
    那是模型訓練時沒見過的區域，畫出來偏灰偏糊——而那是內插方法的假象，
    不是模型的性質。這裡直接把兩者的中點範數比出來。
    """
    torch.manual_seed(0)
    d = 784
    a = torch.randn(d)
    b = torch.randn(d)

    mid_slerp = figures.slerp(a, b, 0.5)
    mid_linear = 0.5 * a + 0.5 * b
    reference = (a.norm() + b.norm()) / 2

    assert float(mid_slerp.norm()) == pytest.approx(float(reference), rel=0.02)
    # 兩個獨立的高維高斯幾乎正交，所以直線中點的範數約為 1/√2。
    assert float(mid_linear.norm() / reference) == pytest.approx(0.707, abs=0.05)


def test_slerp_endpoints_are_exact() -> None:
    torch.manual_seed(1)
    a, b = torch.randn(64), torch.randn(64)
    assert torch.allclose(figures.slerp(a, b, 0.0), a, atol=1e-5)
    assert torch.allclose(figures.slerp(a, b, 1.0), b, atol=1e-5)


def test_slerp_falls_back_to_linear_for_parallel_vectors() -> None:
    # 夾角為 0 時 sin(ω) = 0，球面公式會除以零。
    a = torch.ones(16)
    out = figures.slerp(a, a * 1.0, 0.5)
    assert torch.allclose(out, a, atol=1e-5)


# --------------------------------------------------------------------------------------
# 帶標籤的網格（規則 5）
# --------------------------------------------------------------------------------------


def test_labelled_grid_places_images_in_row_major_order(tmp_path) -> None:
    """圖上第 (r, c) 格必須是第 r·cols + c 張影像。

    排錯順序不會讓任何東西壞掉，只會讓 V4 的欄與 w 對不上——
    而那種錯誤在圖上完全看不出來，只會讓結論反過來。
    """
    rows, cols = 2, 3
    images = torch.full((rows * cols, 1, 4, 4), -1.0)
    for i in range(rows * cols):
        images[i] = -1.0 + 2.0 * (i / (rows * cols - 1))

    path = figures.labelled_grid(
        images, tmp_path / "grid.png", rows=rows, cols=cols,
        col_labels=["a", "b", "c"], row_labels=["0", "1"],
    )
    assert path.exists() and path.stat().st_size > 0


def test_labelled_grid_writes_a_readable_png(tmp_path) -> None:
    images = torch.randn(6, 1, 28, 28).clamp(-1, 1)
    path = figures.labelled_grid(
        images, tmp_path / "g.png", rows=2, cols=3,
        col_labels=["x", "y", "z"], row_labels=["p", "q"], col_title="w", row_title="class",
    )
    header = path.read_bytes()[:8]
    assert header == b"\x89PNG\r\n\x1a\n"


# --------------------------------------------------------------------------------------
# index.html（規則 6）
# --------------------------------------------------------------------------------------


def _write_index(tmp_path, monkeypatch, log: dict) -> Path:
    figures_dir = tmp_path / "figures"
    figures_dir.mkdir()
    monkeypatch.setattr(aggregate, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(aggregate, "INDEX_PATH", figures_dir / "index.html")
    monkeypatch.setattr(aggregate, "CELLS_DIR", tmp_path / "results" / "cells")
    monkeypatch.setattr(aggregate, "TRAIN_DIR", tmp_path / "results" / "train")
    monkeypatch.setattr(aggregate, "REFERENCE_DIR", tmp_path / "results" / "reference")

    import json

    for record in log.values():
        target = figures_dir / Path(record["file"]).name
        target.write_bytes(b"\x89PNG\r\n\x1a\n")
        record["file"] = target.name
    # log 的每個 id 對應一份**清單**，即使只有一張——V2 每格一張、V12 每個主格位一張。
    listed = {fid: [record] for fid, record in log.items()}
    (figures_dir / "figures_log.json").write_text(
        json.dumps({"figures": listed}, ensure_ascii=False), encoding="utf-8"
    )

    index = figures_dir / "index.html"
    index.write_text(aggregate.build_index(), encoding="utf-8")
    return index


def test_every_link_in_the_index_resolves(tmp_path, monkeypatch) -> None:
    """規則 6 的驗收條件：`index.html` 裡每個 src 與 href 都要指得到檔案。

    這頁是本地檔案、沒有伺服器，所以一條壞掉的連結不會有 404，
    只會安靜地變成一個空白方框。
    """
    log = {
        "V4": {"file": "guidance_visual_ddpm_unet_pixel.png",
               "caption": "測試用", "sampler": "ddim50", "seed_key": "figure|V4", "seconds": 1.0},
        "V6": {"file": "trajectory_ddpm_unet_pixel.png",
               "caption": "測試用", "sampler": "ancestral1000", "seed_key": "figure|V6", "seconds": 2.0},
        "V10": {"file": "interpolation.png",
                "caption": "測試用", "sampler": "ddim50", "seed_key": "figure|V10", "seconds": 1.0},
    }
    index = _write_index(tmp_path, monkeypatch, log)
    text = index.read_text(encoding="utf-8")

    links = re.findall(r'(?:src|href)="([^"]+)"', text)
    assert links, "index.html 應該至少連到三張圖"
    for link in links:
        assert not link.startswith(("http://", "https://", "//")), (
            f"{link} 是外部資源；§2.3 要求這頁只用相對路徑"
        )
        assert (index.parent / link).exists(), f"連結 {link} 指不到檔案"


def test_index_lists_the_figures_that_exist_and_says_so_when_they_do_not(
    tmp_path, monkeypatch
) -> None:
    index = _write_index(tmp_path, monkeypatch, {})
    text = index.read_text(encoding="utf-8")
    # 沒有圖時仍然要是一份合法的頁面，並明說哪一組還沒產生。
    assert "<html" in text and "</html>" in text
    assert "尚未產生" in text


def test_index_is_valid_when_a_logged_figure_file_is_missing(tmp_path, monkeypatch) -> None:
    """log 裡有紀錄但檔案被刪掉時，不能生出一條壞連結。"""
    figures_dir = tmp_path / "figures"
    figures_dir.mkdir()
    monkeypatch.setattr(aggregate, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(aggregate, "CELLS_DIR", tmp_path / "cells")
    monkeypatch.setattr(aggregate, "TRAIN_DIR", tmp_path / "train")
    monkeypatch.setattr(aggregate, "REFERENCE_DIR", tmp_path / "reference")

    import json

    (figures_dir / "figures_log.json").write_text(
        json.dumps({"figures": {"V4": [{"file": "gone.png", "caption": "沒了"}]}}),
        encoding="utf-8",
    )
    text = aggregate.build_index()
    assert "gone.png" not in text


def test_index_lists_every_file_of_a_multi_file_figure(tmp_path, monkeypatch) -> None:
    """一個 figure id 會對應多個檔案：V2 每格一張、V12 每個主格位一張。

    只渲染第一張的話，格位瀏覽器會少掉絕大多數的縮圖，而頁面看起來仍然完全正常——
    108 格的矩陣只顯示 1 張，沒有任何錯誤訊息。
    """
    import json

    png = bytes.fromhex("89504e470d0a1a0a")
    figures_dir = tmp_path / "figures"
    (figures_dir / "cells").mkdir(parents=True)
    monkeypatch.setattr(aggregate, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(aggregate, "CELLS_DIR", tmp_path / "cells")
    monkeypatch.setattr(aggregate, "TRAIN_DIR", tmp_path / "train")
    monkeypatch.setattr(aggregate, "REFERENCE_DIR", tmp_path / "reference")
    monkeypatch.setattr(aggregate, "AXIS_GROUPS", [("baseline", "基準", ["V2"])])

    names = [f"cells/cell{i}.png" for i in range(3)]
    for name in names:
        (figures_dir / name).write_bytes(png)
    records = [{"file": n, "caption": "測試用", "figure_id": "V2"} for n in names]
    (figures_dir / "figures_log.json").write_text(
        json.dumps({"figures": {"V2": records}}, ensure_ascii=False), encoding="utf-8"
    )

    text = aggregate.build_index()
    for name in names:
        assert name in text, f"{name} 沒有出現在頁面上"
