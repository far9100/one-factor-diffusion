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

from genlab import registry
from genlab.config import get_profile, replace
from genlab.eval.efficiency import forward_gflops
from genlab.matrix import DIFFUSION_MODELS
from genlab.nn.dit import DiT
from genlab.utils import REFERENCE_DIR, metadata_block, read_json, setup_runtime, utc_timestamp, write_json



# 哪個模型用哪個骨幹、在哪個空間跑，由登錄表決定。潛空間的 U-Net 用同一份 UNetConfig，
# 只把輸入與輸出通道換成 z_ch——這正是軸向 C「只改變操作空間」的意思。
# 形狀由工作目錄的資料集決定（MNIST (1, 28, 28)、Phase 11 的 CIFAR-10 (3, 32, 32)）。


def pixel_shape(profile) -> tuple[int, int, int]:
    return profile.data.image_shape


def build_model(model_name: str, profile) -> tuple[torch.nn.Module, tuple[int, int, int]]:
    """建網路並回它的輸入形狀：像素是資料集的 (C, H, W)，潛空間是 (z_ch, H/4, W/4)。"""
    spec = registry.spec(model_name)
    if not spec.is_diffusion:
        raise ValueError(f"{model_name!r} 不是擴散模型；這支只量 {DIFFUSION_MODELS}")
    side = profile.data.image_size // 4
    shape = (profile.ae.z_channels, side, side) if spec.space == "latent" else pixel_shape(profile)
    return registry.build_network(model_name, profile), shape


# §5 Phase 5 任務 2 的配對規則：d、heads、p 固定，只動 N。
DIT_TOLERANCE = 0.10
DIT_DEPTH_CANDIDATES = tuple(range(6, 16))


def match_dit(profile, target: int) -> dict:
    """掃 N，找出參數量最接近實測 U-Net 的 DiT 設定（§5 Phase 5 任務 2）。

    只動深度是刻意的。軸向 D 要問的是「換一個骨幹」，而不是「換一個調過的骨幹」：
    d、heads、p 一旦跟著一起調，配平就變成一次小型的架構搜尋，
    而 U-Net 那邊並沒有得到同樣的待遇，比較就不公平了。
    §5 只在**沒有任何 N 落進容差**時才允許動 d，而且要說出來。

    每個 block 的參數量是固定的（約 18·d²），所以 N 與參數量是一條直線，
    掃描一定會跨過目標值；`tests/test_dit.py` 有一條測試釘住這個線性關係。
    """
    candidates = []
    for depth in DIT_DEPTH_CANDIDATES:
        config = replace(profile.dit, depth=depth)
        model = DiT(config)
        params = sum(p.numel() for p in model.parameters())
        deviation = (params - target) / target
        candidates.append({
            "depth": depth,
            "params": params,
            "deviation": deviation,
            "within_tolerance": abs(deviation) <= DIT_TOLERANCE,
            "gflops_forward": forward_gflops(model, pixel_shape(profile)),
        })

    inside = [c for c in candidates if c["within_tolerance"]]
    chosen = min(inside, key=lambda c: abs(c["deviation"])) if inside else None
    return {
        "target_params": target,
        "target_source": "results/reference/unet_params.json",
        "tolerance": DIT_TOLERANCE,
        "fixed": {
            "hidden_size": profile.dit.hidden_size,
            "num_heads": profile.dit.num_heads,
            "patch_size": profile.dit.patch_size,
        },
        "candidates": candidates,
        "chosen": chosen,
    }


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="量測模型參數量與前向 FLOPs（plan.md §5 Phase 1／Phase 5）")
    parser.add_argument("--model", required=True, choices=list(DIFFUSION_MODELS))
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

    matching = None
    if args.match_unet:
        if args.model != "ddpm_dit_pixel":
            raise ValueError("--match-unet 只對 ddpm_dit_pixel 有意義（§5 Phase 5 任務 2）")
        unet_json = REFERENCE_DIR / "unet_params.json"
        if not unet_json.exists():
            raise FileNotFoundError(
                f"缺少 {unet_json}；配對的目標必須是**實測**的 U-Net 參數量，"
                "請先跑 scripts/model_report.py --model ddpm_unet_pixel"
            )
        target = read_json(unet_json)["params"]
        matching = match_dit(profile, target)

        print()
        print("=== 配對（d、heads、p 固定，只掃 N）===")
        print(f"目標（實測 U-Net）: {target:,}")
        for candidate in matching["candidates"]:
            mark = "  <= 選中" if candidate is matching["chosen"] else ""
            inside = "在容差內" if candidate["within_tolerance"] else "超出容差"
            print(
                f"  N={candidate['depth']:<3} {candidate['params']:>12,}"
                f"  偏差 {candidate['deviation'] * 100:+6.2f} %  {inside}"
                f"  {candidate['gflops_forward']:.3f} GFLOPs{mark}"
            )
        if matching["chosen"] is None:
            print(
                "\n沒有任何 N 落在 ±10% 內。§5 Phase 5 任務 2 允許此時調整 d，"
                "但那是一個要說明的決定，不由本腳本自行做。"
            )
            return 1
        if matching["chosen"]["depth"] != profile.dit.depth:
            print(
                f"\n選中的 N={matching['chosen']['depth']} 與目前的預設 "
                f"DiTConfig.depth={profile.dit.depth} 不同；§5 要求把選中的設定寫回預設值。"
            )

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
    if matching is not None:
        payload["matching"] = matching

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
