# 量測一個模型的參數量與單次前向的 FLOPs，寫成參考 JSON。
"""模型規模報告。

為什麼要有獨立的一支腳本：§5 Phase 5 要把 DiT 的參數量配到 U-Net 的 ±10% 以內，
而配對的目標必須是**實測值**，不是計畫裡「約 12 M」那個估計。把量測與使用分開，
表格裡的每個規模數字就都有一個可重跑的來源（§2.3 第 1 條）。

FLOPs 用 `torch.utils.flop_counter.FlopCounterMode` 在 batch 1 上量一次前向。
效率比較看的是「每張影像多少計算」，所以 batch 1 才是對的量測點；
每張影像的總成本再乘上 NFE（§4.7 第 5 項）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from genlab.config import UNetConfig, get_profile
from genlab.matrix import MODELS
from genlab.nn.unet import UNet
from genlab.utils import metadata_block, setup_runtime, utc_timestamp, write_json


REFERENCE_DIR = Path("results/reference")

# 哪個模型用哪個骨幹、在哪個空間跑。潛空間的 U-Net 用同一份 UNetConfig，
# 只把輸入與輸出通道換成 z_ch——這正是軸向 C「只改變操作空間」的意思。
PIXEL_SHAPE = (1, 28, 28)


def build_model(model_name: str, profile) -> tuple[torch.nn.Module, tuple[int, int, int]]:
    if model_name in ("ddpm_unet_pixel", "fm_unet_pixel"):
        return UNet(profile.unet), PIXEL_SHAPE
    if model_name == "ddpm_unet_latent":
        z = profile.ae.z_channels
        cfg = UNetConfig(**{**profile.unet.__dict__, "in_channels": z, "out_channels": z})
        return UNet(cfg), (z, 7, 7)
    if model_name == "ddpm_dit_pixel":
        raise NotImplementedError(
            "DiT 在 §5 Phase 5 才實作；屆時本腳本會加上 --match-unet 的搜尋並寫出 dit_matching.json"
        )
    raise ValueError(f"未知模型 {model_name!r}；§4.8 定義的是 {MODELS}")


def forward_gflops(model: torch.nn.Module, shape: tuple[int, int, int]) -> float:
    """單張影像一次前向的 GFLOPs。"""
    from torch.utils.flop_counter import FlopCounterMode

    model.eval()
    x = torch.zeros(1, *shape)
    t = torch.zeros(1, dtype=torch.int64)
    y = torch.zeros(1, dtype=torch.int64)

    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad():
        model(x, t, y)
    return counter.get_total_flops() / 1e9


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="量測模型參數量與前向 FLOPs（plan.md §5 Phase 1／Phase 5）")
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--match-unet", action="store_true", help="Phase 5：搜尋與 U-Net 參數量相配的 DiT 設定")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    start = utc_timestamp()
    profile = get_profile(args.smoke)

    print("=== 設定 ===")
    print(f"argv    : {' '.join(sys.argv)}")
    print(f"model   : {args.model}")
    print(f"profile : {profile.name}")
    print(f"match   : {args.match_unet}")

    if args.match_unet:
        raise NotImplementedError("--match-unet 屬於 §5 Phase 5，DiT 尚未實作")

    model, shape = build_model(args.model, profile)
    params = sum(p.numel() for p in model.parameters())
    gflops = forward_gflops(model, shape)

    print()
    print("=== 結果 ===")
    print(f"input shape : {(1, *shape)}")
    print(f"parameters  : {params:,}")
    print(f"GFLOPs/fwd  : {gflops:.3f}")

    payload = {
        "model": args.model,
        "input_shape": [1, *shape],
        "params": params,
        "gflops_forward": gflops,
        "metadata": metadata_block(start_timestamp=start, config=profile),
    }

    # §4.8 只列舉五個參考 JSON，本腳本負責其中兩個：基準 U-Net 的規模，
    # 以及 Phase 5 的 DiT 配對記錄。其他模型可以量測但不寫檔——§8 禁止產出
    # 計畫沒有要求的檔案，而且共用一個檔名會讓後一次執行覆寫掉前一次的結果。
    filenames = {"ddpm_unet_pixel": "unet_params.json", "ddpm_dit_pixel": "dit_matching.json"}
    filename = filenames.get(args.model)
    if filename is None:
        print(f"\n{args.model} 不在 §4.8 的參考 JSON 清單內，只印出不寫檔")
        return 0
    if args.smoke:
        print(f"\nsmoke 模式：不寫入 {filename}")
        return 0

    out = REFERENCE_DIR / filename
    write_json(out, payload, overwrite=True)
    print(f"\n已寫入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
