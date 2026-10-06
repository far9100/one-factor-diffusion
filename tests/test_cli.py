# 每支腳本的命令列介面都要建得起來（plan.md §3.4）。
"""這支測試補的是一個真實踩到過的缺口。

移除 `train.py` 裡一個看起來沒人用的匯入之後，全套 303 個測試**全部通過**，
但 `python scripts/train.py --model ...` 一執行就 NameError——那個名字還被
argparse 的 `choices=` 用著，而它在 `main()` 裡面，任何只 import 模組的測試都碰不到。

一支腳本壞在 argparse 的建構階段是最貴的一種壞法：它不會在測試裡出現，
只會在有人跑一個要花半小時的訓練時、在第一秒鐘失敗。`--help` 走完整個
parser 的建構然後以 SystemExit(0) 結束，是最便宜的完整覆蓋。

不用 subprocess：那要為每支腳本付一次直譯器啟動加 torch 匯入的成本。
直接載入模組再呼叫 `main()`，torch 只匯入一次。
"""

from __future__ import annotations

import sys

import pytest

from conftest import load_script

SCRIPTS = [
    "aggregate",
    "env_check",
    "evaluate",
    "figures",
    "model_report",
    "reference",
    "rescore",
    "dit_guidance",
    "run_matrix",
    "sample",
    "sampler_check",
    "train",
    "train_ae",
    "train_cost",
    "train_vae",
    "train_gan",
]


@pytest.mark.parametrize("name", SCRIPTS)
def test_script_builds_its_parser(name: str, monkeypatch, capsys) -> None:
    module = load_script(name)
    assert hasattr(module, "main"), f"{name}.py 沒有 main()"

    monkeypatch.setattr(sys, "argv", [f"scripts/{name}.py", "--help"])
    with pytest.raises(SystemExit) as excinfo:
        module.main()
    assert excinfo.value.code == 0

    out = capsys.readouterr().out
    assert out.startswith("usage:"), f"{name}.py --help 沒有印出用法"
