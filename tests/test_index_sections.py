# 檢視頁的主表、格位瀏覽器與無效格位清單（plan.md §4.10；Phase 9 任務 9 補齊）。
"""§4.10 規定檢視頁依序有頁首、主表、F 圖、V 圖、格位瀏覽器（每格一列，連到 V2，主格位另連 V11 與 V12）、Phase 8 的表格、
參考數值與逐類 PRDC，並把無效的格位單獨列出。Phase 8 結束時頁面上只有格位的計數；這裡確認三塊都在、順序對、每條連結都指得到檔案。
"""

from __future__ import annotations

import re

from conftest import load_script
from genlab.matrix import make_cell_id
from genlab.utils import write_json

aggregate = load_script("aggregate")
PNG = bytes.fromhex("89504e470d0a1a0a")


def _page(tmp_path, monkeypatch):
    figures_dir = tmp_path / "figures"
    for name, path in (
        ("FIGURES_DIR", figures_dir), ("INDEX_PATH", figures_dir / "index.html"),
        ("CELLS_DIR", tmp_path / "results" / "cells"), ("TRAIN_RESULTS_DIR", tmp_path / "results" / "train"),
        ("REFERENCE_DIR", tmp_path / "results" / "reference"), ("TABLES_DIR", tmp_path / "results" / "tables"),
    ):
        monkeypatch.setattr(aggregate, name, path)

    main_id = make_cell_id("ddpm_unet_pixel", "ancestral", 1000, 2.0, 0)
    broken_id = make_cell_id("ddpm_unet_pixel", "ddim", 50, 1.0, 1)
    common = {"model": "ddpm_unet_pixel", "tstr": {"accuracy": 0.97}, "features": {"fd": 3.0, "prdc": {"density": 1.0, "coverage": 0.9}}}
    write_json(tmp_path / "results" / "cells" / f"{main_id}.json", {
        **common, "cell_id": main_id, "axis": "baseline", "sampler": "ancestral", "steps": 1000, "w": 2.0, "train_seed": 0,
        "valid": True, "generation": {"nonfinite_count": 0, "max_abs": 1.0},
    })
    write_json(tmp_path / "results" / "cells" / f"{broken_id}.json", {
        **common, "cell_id": broken_id, "axis": "A", "sampler": "ddim", "steps": 50, "w": 1.0, "train_seed": 1,
        "valid": False, "generation": {"nonfinite_count": 12, "max_abs": 1e30},
    })
    for relative in (f"cells/{main_id}.png", "failure_gallery_ddpm_unet_pixel.png", f"memorization/{main_id}.png"):
        (figures_dir / relative).parent.mkdir(parents=True, exist_ok=True)
        (figures_dir / relative).write_bytes(PNG)
    tables = tmp_path / "results" / "tables"
    tables.mkdir(parents=True)
    (tables / "main_table.md").write_text("# 主表\n\n| 設定 | TSTR |\n|---|---|\n| baseline | 0.9700 |\n", encoding="utf-8")

    index = figures_dir / "index.html"
    index.write_text(aggregate.build_index(), encoding="utf-8")
    return index, main_id, broken_id


def test_index_has_the_main_table_the_cell_browser_and_the_invalid_cells_in_order(tmp_path, monkeypatch) -> None:
    index, main_id, broken_id = _page(tmp_path, monkeypatch)
    text = index.read_text(encoding="utf-8")
    headings = ["<h2>主表</h2>", "<h2>F 系列", "<h2>V 系列", "<h2>格位</h2>", "<h2>Phase 8 的表格</h2>"]
    positions = [text.find(heading) for heading in headings]
    assert all(position >= 0 for position in positions) and positions == sorted(positions)
    assert "<td>baseline</td><td>0.9700</td>" in text

    invalid_block = text.split("<h3>無效的格位</h3>")[1].split("<h3>全部格位</h3>")[0]
    assert broken_id in invalid_block and main_id not in invalid_block and "<td>12</td>" in invalid_block

    browser = text.split("<h3>全部格位</h3>")[1]
    assert f'href="cells/{main_id}.png"' in browser
    assert 'href="failure_gallery_ddpm_unet_pixel.png"' in browser and f'href="memorization/{main_id}.png"' in browser
    assert f'href="cells/{broken_id}.png"' not in browser  # 沒有檔案就不連


def test_every_link_in_the_cell_browser_resolves(tmp_path, monkeypatch) -> None:
    index, _, _ = _page(tmp_path, monkeypatch)
    links = re.findall(r'(?:src|href)="([^"]+)"', index.read_text(encoding="utf-8"))
    assert len(links) >= 3
    for link in links:
        assert not link.startswith(("http://", "https://", "//"))
        assert (index.parent / link).exists(), f"連結 {link} 指不到檔案"


def test_the_invalid_list_says_so_when_every_cell_is_valid(tmp_path, monkeypatch) -> None:
    index, _, broken_id = _page(tmp_path, monkeypatch)
    (tmp_path / "results" / "cells" / f"{broken_id}.json").unlink()
    text = aggregate.build_index()
    assert "沒有無效的格位" in text
