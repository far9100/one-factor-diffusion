# 環境檢查：在新機器上第一個要跑的腳本。確認 PyTorch 看得到這張 GPU、
# 而且手上的 wheel 真的內含這張 GPU 的架構程式碼，否則後面每一次核心啟動都會失敗。
"""檢查 CUDA 環境是否符合 plan.md §3.1 的要求。

為什麼需要這支腳本：RTX 5070 是 Blackwell 世代，compute capability 12.0（`sm_120`）。
PyTorch 的 wheel 內含的是「為哪幾個架構預先編譯好的核心」清單，也就是 `get_arch_list()`。
如果手上的 wheel 是為較舊 CUDA 編譯的（清單裡沒有 `sm_120`），`import torch` 與
`torch.cuda.is_available()` 都會若無其事地成功，卻在第一次真正啟動核心時才炸掉——
而那時你可能已經跑了半小時的訓練。所以這裡除了印版本，還會實際跑一次矩陣乘法與
一次卷積，把失敗提前到第一分鐘。

不寫 JSON：plan.md §4.8 列舉了 `results/reference/` 下所有參考 JSON，本腳本不在其中，
而 §8 規定不產出計畫沒要求的檔案，因此這裡只印到標準輸出。
"""

from __future__ import annotations

import argparse
import sys


def _fmt_gib(n_bytes: int) -> str:
    return f"{n_bytes / 1024 ** 3:.2f} GiB"


def _force_utf8_console() -> None:
    """讓標準輸出用 UTF-8。

    Windows 上 Python 3.12 的 stdout 預設跟隨系統 locale（本機是 cp950），
    而 plan.md §2.2 規定所有散文用繁體中文，於是每支腳本印出的設定與結論都會變亂碼，
    重導到檔案時甚至可能丟出 UnicodeEncodeError。這裡在任何輸出之前先固定編碼。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


def main() -> int:
    _force_utf8_console()
    parser = argparse.ArgumentParser(description="檢查 CUDA 環境（plan.md §3.1）")
    # --smoke 是 §3.4 要求每支腳本都要接受的旗標。本腳本沒有小型化的餘地，
    # 檢查本身就已經很便宜，所以這裡接受但不改變行為。
    parser.add_argument("--smoke", action="store_true", help="接受但無作用；環境檢查沒有小型化版本")
    args = parser.parse_args()

    print("=== 設定 ===")
    print(f"argv        : {' '.join(sys.argv)}")
    print(f"smoke       : {args.smoke}")

    import torch

    print()
    print("=== 版本 ===")
    print(f"python      : {sys.version.split()[0]}")
    print(f"torch       : {torch.__version__}")
    print(f"torch.cuda  : {torch.version.cuda}")
    print(f"cudnn       : {torch.backends.cudnn.version()}")
    try:
        import torchvision

        print(f"torchvision : {torchvision.__version__}")
    except ImportError:
        print("torchvision : 未安裝")

    failures: list[str] = []

    print()
    print("=== CUDA ===")
    available = torch.cuda.is_available()
    print(f"available   : {available}")
    if not available:
        failures.append("torch.cuda.is_available() 為 False")
        _report(failures)
        return 1

    arch_list = torch.cuda.get_arch_list()
    capability = torch.cuda.get_device_capability()
    device_name = torch.cuda.get_device_name(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info()

    print(f"device      : {device_name}")
    print(f"capability  : {capability[0]}.{capability[1]}")
    print(f"arch list   : {arch_list}")
    print(f"VRAM free   : {_fmt_gib(free_bytes)} / {_fmt_gib(total_bytes)}")

    # 這張卡自己回報的架構，就是 wheel 裡必須存在的那一個。硬寫 sm_120 會讓這支腳本
    # 只對一台機器有意義，所以改成從裝置推導再比對。
    required_arch = f"sm_{capability[0]}{capability[1]}"
    print(f"required    : {required_arch}")
    if required_arch not in arch_list:
        failures.append(
            f"{required_arch} 不在 torch 的 arch list 內；這個 wheel 沒有為本裝置預先編譯核心"
        )

    # TF32：plan.md §3.1 要求 fp32 搭配 TF32。allow_tf32 這組旗標自 PyTorch 2.9 起棄用，
    # 官方也明說不支援新舊混用，所以優先用新 API，只有在新屬性不存在時才回退。
    print()
    print("=== 數值設定 ===")
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        torch.backends.cudnn.conv.fp32_precision = "tf32"
        print("tf32 api    : fp32_precision（新 API）")
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("tf32 api    : allow_tf32（舊 API 回退）")

    # 實際啟動核心。前面所有檢查都只是讀屬性，只有這裡會真的編譯／載入 GPU 程式碼。
    print()
    print("=== 核心啟動 ===")
    device = torch.device("cuda:0")
    try:
        a = torch.randn(512, 512, device=device)
        b = torch.randn(512, 512, device=device)
        c = a @ b
        torch.cuda.synchronize()
        print(f"matmul      : ok，輸出 {tuple(c.shape)}，總和有限={bool(torch.isfinite(c.sum()))}")
    except Exception as exc:  # noqa: BLE001 - 這裡就是要把任何失敗都回報成環境問題
        failures.append(f"GPU 矩陣乘法失敗：{type(exc).__name__}: {exc}")

    try:
        # 用本專案實際會跑的形狀：MNIST 是 28×28 單通道，U-Net 第一層是 3×3 卷積。
        x = torch.randn(8, 1, 28, 28, device=device)
        conv = torch.nn.Conv2d(1, 64, kernel_size=3, padding=1).to(device)
        y = conv(x)
        torch.cuda.synchronize()
        print(f"conv2d      : ok，輸出 {tuple(y.shape)}，總和有限={bool(torch.isfinite(y.sum()))}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"GPU 卷積失敗：{type(exc).__name__}: {exc}")

    _report(failures)
    return 1 if failures else 0


def _report(failures: list[str]) -> None:
    print()
    print("=== 結果 ===")
    if failures:
        for item in failures:
            print(f"FAIL: {item}")
    else:
        print("PASS: 環境符合 plan.md §3.1")


if __name__ == "__main__":
    raise SystemExit(main())
