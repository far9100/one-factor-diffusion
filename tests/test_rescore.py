# scripts/rescore.py 的測試（plan.md §4.7 第 6 項，Phase 9）。
"""重打分只讀已存的集合、不補生成、永不覆寫；缺口語意與 `run_matrix.py` 一致；無條件的格位在每個空間都用
協定 judge 的預測分組；協定 judge 的紀錄與 `evaluate.py` 走的 `report.feature_metrics` 相同；`--check` 只在容差之內通過。
"""

from __future__ import annotations

import pytest
import torch

from conftest import load_script
from genlab.config import smoke_profile
from genlab.data import Split, to_uint8
from genlab.eval import feature_spaces
from genlab.eval.report import feature_metrics
from genlab.generate import load_generated, save_generated
from genlab.matrix import build_ablation_matrix, build_matrix
from genlab.nn.classifier import Classifier
from genlab.utils import read_json, write_json

rescore = load_script("rescore")


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """把重打分碰得到的檔案系統依賴都指到暫存目錄；生成集合的根在正式執行時是活的，一定要隔離。"""
    import genlab.generate as generate_module

    monkeypatch.setattr(rescore, "CELLS_DIR", tmp_path / "cells")
    monkeypatch.setattr(rescore, "ABLATION_CELLS_DIR", tmp_path / "ablation")
    monkeypatch.setattr(rescore, "ROBUSTNESS_DIR", tmp_path / "robustness")
    monkeypatch.setattr(generate_module, "GENERATED_DIR", tmp_path / "generated")
    monkeypatch.setattr(feature_spaces, "file_sha256", lambda path: "0" * 64)
    return tmp_path


def _store(isolated, cell_id: str, fake_test, *, directory: str = "cells", unconditional: bool = False) -> None:
    save_generated(cell_id, to_uint8(fake_test.images), fake_test.labels, metadata={}, generation={}, root=isolated / "generated")
    block = None if unconditional else {"accuracy": 0.5}
    write_json(isolated / directory / f"{cell_id}.json", {
        "cell_id": cell_id, "tstr": block, "trts": block,
        "features": {"fd": 1.0, "prdc": {"labels_source": "judge" if unconditional else "conditioning"}},
    })


def _judge() -> Classifier:
    torch.manual_seed(0)
    return Classifier(smoke_profile().classifier).eval()


def _run(fake_test, monkeypatch, cells, space_name, space, protocol_judge, *, ablation: bool = False) -> dict:
    monkeypatch.setattr(feature_spaces, "load_space", lambda name, profile, device, checkpoint_dir=None: space)
    real_test = Split(images=fake_test.images, labels=fake_test.labels)
    return rescore.rescore_space(
        space_name, cells, smoke_profile(), torch.device("cpu"),
        ablation=ablation, real_test=real_test, protocol_judge=protocol_judge, smoke=False,
    )


def test_rescore_writes_a_record_once_and_never_overwrites(isolated, fake_test, monkeypatch) -> None:
    cell = build_matrix()[0]
    _store(isolated, cell.cell_id, fake_test)
    judge = _judge()
    first = _run(fake_test, monkeypatch, [cell], "judge", judge, judge)
    path = isolated / "robustness" / "judge" / f"{cell.cell_id}.json"
    record = read_json(path)
    assert first["written"] == 1
    assert (record["cell_id"], record["space"], record["matrix"]) == (cell.cell_id, "judge", "main")
    assert {"precision", "recall", "density", "coverage", "per_class", "labels_source"} <= set(record["features"]["prdc"])
    assert record["features"]["prdc"]["labels_source"] == "conditioning"
    assert 0.0 <= record["trts"]["accuracy"] <= 1.0 and len(record["trts"]["per_class"]) == 10
    assert record["space_checkpoint_sha256"] == "0" * 64
    assert record["metadata"]["generated_file"].endswith(f"{cell.cell_id}.pt")

    before = path.read_text(encoding="utf-8")
    second = _run(fake_test, monkeypatch, [cell], "judge", judge, judge)
    assert second["written"] == 0 and second["existing"] == 1
    assert path.read_text(encoding="utf-8") == before


def test_the_protocol_judge_record_matches_what_evaluate_computes(isolated, fake_test, monkeypatch) -> None:
    cell = build_matrix()[0]
    _store(isolated, cell.cell_id, fake_test)
    judge = _judge()
    _run(fake_test, monkeypatch, [cell], "judge", judge, judge)
    record = read_json(isolated / "robustness" / "judge" / f"{cell.cell_id}.json")
    generated = load_generated(cell.cell_id, root=isolated / "generated")
    with torch.no_grad():
        expected = feature_metrics(judge, generated, Split(images=fake_test.images, labels=fake_test.labels), smoke_profile())
    assert record["features"]["fd"] == expected["fd"]
    for name in ("precision", "recall", "density", "coverage"):
        assert record["features"]["prdc"][name] == expected["prdc"][name]
    assert feature_spaces.agreement(record, {"features": expected, "trts": record["trts"]})["passed"]


def test_a_missing_generated_set_is_reported_and_never_generated(isolated, fake_test, monkeypatch) -> None:
    import genlab.generate as generate_module

    cell = build_matrix()[0]
    write_json(isolated / "cells" / f"{cell.cell_id}.json", {"cell_id": cell.cell_id, "tstr": None, "trts": None, "features": {}})

    def forbidden(*args, **kwargs):
        raise AssertionError("重打分不可以生成")

    monkeypatch.setattr(generate_module, "generate_set", forbidden)
    monkeypatch.setattr(generate_module, "save_generated", forbidden)
    judge = _judge()
    counts = _run(fake_test, monkeypatch, [cell], "judge", judge, judge)
    assert (counts["written"], counts["skipped"]) == (0, 1)
    assert not (isolated / "robustness" / "judge" / f"{cell.cell_id}.json").exists()
    assert rescore.missing_reason(rescore.status(cell, "judge", ablation=False, smoke=False)) == "缺生成集合"
    assert not hasattr(rescore, "ensure_generated") and not hasattr(rescore, "generate_set")


def test_unconditional_cells_group_by_the_protocol_judge_in_every_space(isolated, fake_test, monkeypatch) -> None:
    cell = build_matrix()[0]
    _store(isolated, cell.cell_id, fake_test, unconditional=True)
    fitted = feature_spaces.fit_pixel_pca(fake_test.images, n_components=8)
    pca = feature_spaces.PixelPCASpace(fitted["mean"], fitted["components"]).eval()
    judge = _judge()
    calls = []
    real_predict = rescore.predict

    def spy(model, images, *args, **kwargs):
        calls.append(model)
        return real_predict(model, images, *args, **kwargs)

    monkeypatch.setattr(rescore, "predict", spy)
    _run(fake_test, monkeypatch, [cell], "pixel_pca", pca, judge)
    record = read_json(isolated / "robustness" / "pixel_pca" / f"{cell.cell_id}.json")
    assert calls == [judge]
    assert record["features"]["prdc"]["labels_source"] == "judge"
    assert record["trts"] is None


def test_ablation_cells_are_read_from_the_ablation_directory(isolated, fake_test, monkeypatch) -> None:
    cell = build_ablation_matrix()[0]
    _store(isolated, cell.cell_id, fake_test, directory="ablation")
    judge = _judge()
    counts = _run(fake_test, monkeypatch, [cell], "judge", judge, judge, ablation=True)
    assert counts["written"] == 1
    assert read_json(isolated / "robustness" / "judge" / f"{cell.cell_id}.json")["matrix"] == "ablation"
    # 主矩陣的目錄裡沒有這一格：不加 --ablation 看就是「格位未評估」
    assert rescore.missing_reason(rescore.status(cell, "judge_s1", ablation=False, smoke=False)) == "格位未評估"


def test_missing_prints_nothing_once_every_record_exists(isolated, fake_test, monkeypatch, capsys) -> None:
    cell = build_matrix()[0]
    _store(isolated, cell.cell_id, fake_test)
    rescore.do_missing([cell], ["judge"], ablation=False, smoke=False)
    assert capsys.readouterr().out == f"judge\t{cell.cell_id}\t未重打分\n"
    judge = _judge()
    _run(fake_test, monkeypatch, [cell], "judge", judge, judge)
    capsys.readouterr()
    rescore.do_missing([cell], ["judge"], ablation=False, smoke=False)
    assert capsys.readouterr().out == ""


def test_check_fails_on_drift_and_on_missing_records(isolated, capsys) -> None:
    cell = build_matrix()[0]
    prdc = {"precision": 0.9, "recall": 0.8, "density": 1.0, "coverage": 0.85}
    write_json(isolated / "cells" / f"{cell.cell_id}.json", {"features": {"fd": 10.0, "prdc": prdc}, "trts": {"accuracy": 0.98}})
    assert rescore.do_check([cell], ablation=False) == 1  # 還沒有紀錄
    path = isolated / "robustness" / "judge" / f"{cell.cell_id}.json"
    write_json(path, {"features": {"fd": 10.0, "prdc": dict(prdc)}, "trts": {"accuracy": 0.98}})
    assert rescore.do_check([cell], ablation=False) == 0
    write_json(path, {"features": {"fd": 10.5, "prdc": dict(prdc)}, "trts": {"accuracy": 0.98}}, overwrite=True)
    assert rescore.do_check([cell], ablation=False) == 1
    assert "超出容差" in capsys.readouterr().out
