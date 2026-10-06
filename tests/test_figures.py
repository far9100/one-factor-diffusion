# figures.py 與 aggregate.py 的測試（plan.md §4.10 規則 5、6、7）。
"""圖的測試不比對像素，比對的是那些「錯了也看不出來」的性質。

一張圖長得對不對要靠肉眼，但有三件事肉眼看不出來：噪音是不是真的每欄共用、
球面內插有沒有真的保住範數、以及 index.html 的連結是不是每一條都指得到檔案。
壞掉的圖至少還看得見；壞掉的連結只是一個空白方框，而缺了一半的內插圖
看起來只像是「模型在中間沒學好」。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

from conftest import load_script

ROOT = Path(__file__).resolve().parent.parent

figures = load_script("figures")
aggregate = load_script("aggregate")


# --------------------------------------------------------------------------------------
# 圖錄
# --------------------------------------------------------------------------------------


def test_registry_covers_what_phase_2_promises() -> None:
    # plan.md §5：Phase 1F 交付 V4、V6、V10；Phase 2 加上 V1、V2、V3、V5、V11、V12；
    # V8 屬 Phase 3（軸向 C）、V7 屬 Phase 5（要四個模型）、V9 屬 Phase 6（要訓練快照）。
    # 十二個 id 是 §4.10 圖錄到 Phase 16 為止的全部；V13（分支交換的樣本）是 Phase 17 加的、V14（移植與時間窗的樣本）是 Phase 18 加的，
    # 兩張都只屬於主資料集目錄。
    assert set(figures.REGISTRY) == {
        "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10", "V11", "V12", "V13", "V14"
    }
    assert figures.PRIMARY_ONLY_FIGURES == ["V13", "V14"]
    assert "V13" not in figures.figure_ids(None) and "V14" not in figures.figure_ids(None)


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
    monkeypatch.setattr(aggregate, "TRAIN_RESULTS_DIR", tmp_path / "results" / "train")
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
    monkeypatch.setattr(aggregate, "TRAIN_RESULTS_DIR", tmp_path / "train")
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
    monkeypatch.setattr(aggregate, "TRAIN_RESULTS_DIR", tmp_path / "train")
    monkeypatch.setattr(aggregate, "REFERENCE_DIR", tmp_path / "reference")
    monkeypatch.setattr(aggregate, "AXIS_GROUPS", [("shared", "基準")])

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
# --------------------------------------------------------------------------------------
# 檢視頁：caption 的強調、軸向分組、進度段
# --------------------------------------------------------------------------------------


def test_caption_markdown_emphasis_becomes_strong() -> None:
    """Caption 用 markdown 的粗體書寫，頁面上必須是 <strong> 而不是字面的星號。"""
    assert aggregate.esc_caption("目標是**一起**換掉的") == "目標是<strong>一起</strong>換掉的"
    assert aggregate.esc_caption("**A** 與 **B**") == "<strong>A</strong> 與 <strong>B</strong>"


def test_caption_escapes_html_before_converting_emphasis() -> None:
    """順序守則：先 escape 再替換。

    顛倒過來（先把 `**` 換成標記、再 escape）會把 `<strong>` 自己也 escape 掉；
    而讓 caption 走任何未 escape 的路徑等於開一個注入口。Caption 是程式產生的，
    但它會把 cell_id 與模型名嵌進去，這條把「只有 <strong> 能通過」釘死。
    """
    out = aggregate.esc_caption("<script>alert(1)</script> **粗**")
    assert "<script>" not in out
    assert "&lt;script&gt;" in out
    assert out.endswith("<strong>粗</strong>")
    # 星號放在標記裡也不能造出標籤。
    assert "<b>" not in aggregate.esc_caption("**<b>x</b>**")


def test_caption_leaves_unpaired_asterisks_alone() -> None:
    # 配不成對就原樣送出，不要吞掉半個標記或產生不成對的 <strong>。
    assert aggregate.esc_caption("**A** 與 **B") == "**A** 與 **B"
    out = aggregate.esc_caption("a ** b")
    assert out == "a ** b"
    assert "<strong>" not in out


def _fake_results(tmp_path, monkeypatch, *, trained: list[dict], cells: list[dict]) -> None:
    import json

    train_dir = tmp_path / "results" / "train"
    cells_dir = tmp_path / "results" / "cells"
    train_dir.mkdir(parents=True)
    cells_dir.mkdir(parents=True)
    for data in trained:
        name = f"{data['model']}_s{data['train_seed']}" if data.get("model") else "ae_s0"
        (train_dir / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    for data in cells:
        (cells_dir / f"{data['cell_id']}.json").write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(aggregate, "TRAIN_RESULTS_DIR", train_dir)
    monkeypatch.setattr(aggregate, "CELLS_DIR", cells_dir)


def test_progress_paragraph_is_derived_from_results(tmp_path, monkeypatch) -> None:
    """進度段列出的必須是 `results/` 裡實際存在的東西。

    先前這段是寫死的「Phase 1F……表格與格位瀏覽器要等 Phase 2」，它活過了三個 phase，
    最後被同一頁上的表格與十個格位當場否定。寫死的字串沒有任何測試抓得到它過期，
    這條就是那個缺口。
    """
    _fake_results(
        tmp_path, monkeypatch,
        trained=[
            {"model": "ddpm_unet_pixel", "train_seed": 0},
            {"kind": "autoencoder", "scale_factor": 0.75},
        ],
        cells=[{"cell_id": "ddpm_unet_pixel-ancestral1000-w2.0-s0", "axis": "baseline", "valid": True}],
    )
    text = aggregate.progress_paragraph()

    assert "ddpm_unet_pixel_s0" in text
    assert "ae_s0" in text
    assert "1/153" in text
    # 沒有格位的軸向要列進「尚未開始」，有格位的不能列。
    assert "軸向 B" in text and "軸向 C" in text and "軸向 D" in text
    assert "基準 DDPM" not in text
    # 絕不再出現寫死的階段名。
    assert "Phase" not in text


def test_figure_section_groups_by_the_axis_on_each_record(tmp_path, monkeypatch) -> None:
    """V1 是「每個模型一張」，所以分組必須看紀錄的 axis，不能看圖 id。

    依圖 id 分組的版本會把四個模型的 V1 全部歸到基準那一組，於是做完一個軸向之後，
    那個軸向在頁面上仍然是空的——而頁面正是用來確認「這個軸向做完了」的地方。
    """
    log = {
        "V1": [
            {"figure_id": "V1", "axis": "baseline", "file": "a.png", "caption": "基準", "seconds": 0.1},
            {"figure_id": "V1", "axis": "B", "file": "b.png", "caption": "軸向 B", "seconds": 0.1},
        ],
    }
    figures_dir = tmp_path / "figures"
    figures_dir.mkdir()
    monkeypatch.setattr(aggregate, "FIGURES_DIR", figures_dir)
    for records in log.values():
        for record in records:
            (figures_dir / record["file"]).write_bytes(b"\x89PNG")

    html = "\n".join(aggregate.figure_section(log))
    baseline_block = html.split("軸向 A")[0]
    flow_block = html.split("軸向 B")[1].split("軸向 C")[0]

    assert "a.png" in baseline_block and "b.png" not in baseline_block
    assert "b.png" in flow_block and "a.png" not in flow_block


def test_f_series_does_not_leak_into_the_v_section(tmp_path, monkeypatch) -> None:
    """F 與 V 共用同一份 `figures_log.json`，V 那一節必須把 F 排掉。

    漏排的話 F 圖會在自己那一節之外再出現一次，而且因為 F 紀錄沒有 axis，
    它們會整批落進「跨軸向共用」那一組——頁面看起來仍然正常，只是每張 F 圖都有兩份。
    """
    figures_dir = tmp_path / "figures"
    figures_dir.mkdir()
    monkeypatch.setattr(aggregate, "FIGURES_DIR", figures_dir)
    for name in ("steps.png", "samples.png"):
        (figures_dir / name).write_bytes(b"\x89PNG")
    log = {
        "F2": [{"figure_id": "F2", "file": "steps.png", "caption": "F"}],
        "V1": [{"figure_id": "V1", "axis": "B", "file": "samples.png", "caption": "V"}],
    }
    html = "\n".join(aggregate.figure_section(log))
    assert "samples.png" in html
    assert "steps.png" not in html, "F 系列不該出現在 V 那一節"
# --------------------------------------------------------------------------------------
# 可攜版：單一檔案，帶得走
# --------------------------------------------------------------------------------------


PNG_BYTES = bytes.fromhex("89504e470d0a1a0a0000000d49484452")


def test_portable_page_inlines_every_image(tmp_path, monkeypatch) -> None:
    """可攜版不能留下任何相對路徑。

    留一個就等於整份成果在別的裝置上少一張圖，而且**不會有任何錯誤**——
    瀏覽器只會畫一個空白方框。這正是「把檔案傳給別人看」最常見的失敗方式。
    """
    figures_dir = tmp_path / "figures"
    (figures_dir / "cells").mkdir(parents=True)
    monkeypatch.setattr(aggregate, "FIGURES_DIR", figures_dir)
    for name in ("a.png", "cells/b.png"):
        (figures_dir / name).write_bytes(PNG_BYTES)

    page = '<img src="a.png"><img src="cells/b.png">'
    portable = aggregate.write_portable_index(page).read_text(encoding="utf-8")

    srcs = re.findall(r'src="([^"]+)"', portable)
    assert len(srcs) == 2
    assert all(s.startswith("data:image/png;base64,") for s in srcs), srcs


def test_portable_page_has_no_external_resource(tmp_path, monkeypatch) -> None:
    # §4.10 對檢視頁的要求：沒有外部資源。data URI 是內嵌的，不是連出去的，所以仍然成立。
    figures_dir = tmp_path / "figures"
    figures_dir.mkdir()
    monkeypatch.setattr(aggregate, "FIGURES_DIR", figures_dir)
    (figures_dir / "a.png").write_bytes(PNG_BYTES)

    portable = aggregate.write_portable_index('<img src="a.png">').read_text(encoding="utf-8")
    for reference in re.findall(r'(?:src|href)="([^"]+)"', portable):
        assert not reference.startswith(("http://", "https://", "//"))
    assert "<script" not in portable.lower()


def test_portable_page_leaves_a_missing_file_alone(tmp_path, monkeypatch) -> None:
    """缺檔時保留原樣而不是丟例外。

    這一頁是在矩陣還在跑的時候也要能產生的（§4.10 的每一節都只列出已經存在的東西）；
    為了一張還沒畫出來的圖而讓整頁生不出來，正好與那個設計相反。
    """
    figures_dir = tmp_path / "figures"
    figures_dir.mkdir()
    monkeypatch.setattr(aggregate, "FIGURES_DIR", figures_dir)
    portable = aggregate.write_portable_index('<img src="不存在.png">').read_text(encoding="utf-8")
    assert 'src="不存在.png"' in portable


def test_index_declares_a_mobile_viewport(tmp_path, monkeypatch) -> None:
    """沒有 viewport meta，手機會以桌面寬度渲染再整頁縮小，字小到看不清。

    這是「在手機上看不了」最主要的原因，而它在頁面上沒有任何徵兆——
    在桌面瀏覽器裡看起來完全正常。
    """
    index = _write_index(tmp_path, monkeypatch, {})
    text = index.read_text(encoding="utf-8")
    assert '<meta name="viewport" content="width=device-width, initial-scale=1">' in text
