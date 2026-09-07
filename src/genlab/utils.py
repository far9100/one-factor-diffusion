# 共用工具：執行環境設定、種子推導、metadata 區塊、JSON 讀寫、計時。
"""讓每個數字都能回推到產生它的參數。

plan.md §2.3 第 1 條：「無法追溯到其參數的數字不是結果。」本模組提供那個追溯鏈的兩端——
`metadata_block()` 把版本、裝置、設定與種子一起寫進每份結果 JSON，
`derive_seed()` 讓每個種子都來自一個具名字串，而不是手挑的數字。
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


# --------------------------------------------------------------------------------------
# 執行環境
# --------------------------------------------------------------------------------------


def force_utf8_console() -> None:
    """把 stdout / stderr 固定為 UTF-8。

    Windows 上 Python 3.12 的標準輸出跟隨系統 locale（本機是 cp950），
    而 §2.2 規定所有散文用繁體中文，於是每支腳本印出的設定會變亂碼，
    重導到檔案時還可能丟出 UnicodeEncodeError。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


def setup_numerics() -> str:
    """依 §3.1 開啟 TF32，回傳實際用到的 API 名稱以便寫進 metadata。

    `allow_tf32` 這組旗標自 PyTorch 2.9 起棄用，官方文件明說不支援新舊混用，
    所以只在新屬性不存在時才回退，絕不同時設定兩者。
    """
    import torch

    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        torch.backends.cudnn.conv.fp32_precision = "tf32"
        return "fp32_precision"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return "allow_tf32"


def setup_runtime() -> str:
    """每支腳本開頭呼叫一次：固定輸出編碼並設定數值模式。"""
    force_utf8_console()
    return setup_numerics()


# --------------------------------------------------------------------------------------
# 種子（§2.3 第 2 條）
# --------------------------------------------------------------------------------------


def derive_seed(key: str) -> int:
    """從具名字串推導一個 32 位元種子。

    為什麼不直接挑數字：逐格手挑種子等於給了挑選結果的自由度。改成從一個描述用途與
    格位的字串雜湊出來，種子就變成可稽核的——看到 `gen|ddpm_unet_pixel|s0`
    就知道它是什麼，而且任何人都能重算。

    取 sha256 前 8 個十六進位字元（< 2³²），因為 `numpy.random.seed` 的上限剛好是 2³²−1，
    torch 與 random 也都接受這個範圍。
    """
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)


def seed_everything(seed: int) -> None:
    """把 torch、numpy 與 random 一起播種。

    §2.3 第 3 條只要求種子的來源可追溯，不要求跨 GPU 的位元級重現，
    所以這裡不強制 cuDNN 的 deterministic 模式——那會大幅拖慢卷積，
    而本專案的每一個結論都建立在三個訓練種子的 mean ± std 上，不靠單次逐位元相同。
    """
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------------------
# metadata（§4.8）
# --------------------------------------------------------------------------------------


def git_commit() -> str:
    """目前的 commit；不在 git 倉庫內時回傳 "unknown"。"""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def to_plain(obj: Any) -> Any:
    """把 dataclass、tuple 等轉成可 JSON 序列化的結構。"""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


# §4.8 規定的 metadata 鍵。測試會直接比對這個常數，所以新增欄位一定要同步改計畫。
METADATA_KEYS = (
    "start_timestamp",
    "end_timestamp",
    "argv",
    "git_commit",
    "torch",
    "cuda",
    "cudnn",
    "gpu",
    "config",
    "seeds",
    "checkpoint",
    "generated_file",
    "generation_batch",
)

SEED_KEYS = ("train", "gen", "tstr")


def metadata_block(
    *,
    start_timestamp: str,
    config: Any,
    seeds: dict[str, int | None] | None = None,
    checkpoint: str | Path | None = None,
    generated_file: str | Path | None = None,
    generation_batch: int | None = None,
    end_timestamp: str | None = None,
) -> dict[str, Any]:
    """組出 §4.8 的 metadata 區塊。

    版本與裝置資訊在這裡即時查詢而非由呼叫端傳入，是為了避免「記錄的環境」與
    「實際跑的環境」不一致——那正是最難事後察覺的一種再現性失效。
    """
    torch_version = cuda_version = cudnn_version = gpu_name = None
    try:
        import torch

        torch_version = torch.__version__
        cuda_version = torch.version.cuda
        cudnn_version = torch.backends.cudnn.version()
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except ImportError:
        pass

    seed_block = {key: None for key in SEED_KEYS}
    if seeds:
        unknown = set(seeds) - set(SEED_KEYS)
        if unknown:
            raise ValueError(f"未知的種子欄位：{sorted(unknown)}；§4.8 只定義 {SEED_KEYS}")
        seed_block.update(seeds)

    return {
        "start_timestamp": start_timestamp,
        "end_timestamp": end_timestamp if end_timestamp is not None else utc_timestamp(),
        "argv": list(sys.argv),
        "git_commit": git_commit(),
        "torch": torch_version,
        "cuda": cuda_version,
        "cudnn": cudnn_version,
        "gpu": gpu_name,
        "config": to_plain(config),
        "seeds": seed_block,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "generated_file": str(generated_file) if generated_file is not None else None,
        "generation_batch": generation_batch,
    }


# --------------------------------------------------------------------------------------
# JSON 讀寫
# --------------------------------------------------------------------------------------


def write_json(path: str | Path, payload: Any, *, overwrite: bool = False) -> Path:
    """寫出結果 JSON。

    預設拒絕覆寫：§2.4 第 3 條要求「永不覆寫既有的結果 JSON」，重算前必須在一個
    說明理由的 commit 裡先刪掉舊檔。靜默覆寫會讓表格裡的數字失去出處。
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} 已存在；依 §2.4 第 3 條，重算前要先在一個說明理由的 commit 裡刪除它")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(to_plain(payload), ensure_ascii=False, indent=2, sort_keys=False)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------
# 影像網格
# --------------------------------------------------------------------------------------


def save_image_grid(images, path, *, nrow: int) -> "Path":
    """把一批 [-1, 1] 的影像存成網格 PNG。

    用 torchvision 的 `make_grid` / `save_image`（§2.1 允許的兩個函式）。
    影像先線性映回 [0, 1]，且**不再** clamp：到這一步影像已經是 uint8 往返過的
    像素，值域本來就在範圍內；若在這裡再 clamp 一次，網格看到的就與寫進
    生成集合的不是同一份資料，肉眼檢查也就失去了它該有的診斷力。
    """
    from pathlib import Path as _Path

    from torchvision.utils import make_grid, save_image

    path = _Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    grid = make_grid(images.detach().cpu().float().add(1.0).div(2.0), nrow=nrow, padding=2)
    save_image(grid, str(path))
    return path


# --------------------------------------------------------------------------------------
# 計時
# --------------------------------------------------------------------------------------


@contextlib.contextmanager
def timed(label: str = "") -> Iterator[dict[str, float]]:
    """量測一段區塊的 wall-clock 秒數。

    有 CUDA 時先 synchronize 再停錶：核心啟動是非同步的，不同步的話量到的是
    「送出工作的時間」而不是「做完工作的時間」，生成時間會被嚴重低估。
    """
    result: dict[str, float] = {}

    def _sync() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except ImportError:
            pass

    _sync()
    start = time.perf_counter()
    try:
        yield result
    finally:
        _sync()
        result["seconds"] = time.perf_counter() - start
        if label:
            result["label"] = label  # type: ignore[assignment]


__all__ = [
    "METADATA_KEYS",
    "SEED_KEYS",
    "derive_seed",
    "force_utf8_console",
    "git_commit",
    "metadata_block",
    "read_json",
    "save_image_grid",
    "seed_everything",
    "setup_numerics",
    "setup_runtime",
    "timed",
    "to_plain",
    "utc_timestamp",
    "write_json",
]
