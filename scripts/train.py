# 訓練一個擴散網路（plan.md §4.5、§5 Phase 1 任務 4）。
"""所有擴散網路共用這一支腳本（VAE 與 GAN 各有自己的 `train_vae.py`、`train_gan.py`）。

`--model` 接受四類名字：
- 四個基底模型：基準 `ddpm_unet_pixel`、Flow Matching 的 `fm_unet_pixel`、潛空間的 `ddpm_unet_latent`、
  DiT 骨幹的 `ddpm_dit_pixel`（`matrix.DIFFUSION_MODELS`）。
- CIFAR-10 先導目錄的四個預算探針（`matrix.PILOT_VARIANTS`）。
- 主資料集目錄的三個變因組合（`matrix.COMBINATION_MODELS`：`fm_unet_latent`、`ddpm_dit_latent`、`fm_dit_latent`）。
- 主資料集目錄的三個變體（`matrix.PRIMARY_VARIANTS`）：兩個預算探針與 patch 2 的潛空間 DiT。
預算探針沒有「從頭訓練」這條路：它們從 origin 網路跑完之後的 `_last.pt` 接著訓練到更長的預算（plan.md §4.5）。

軸向 B 與 C 的接法本身就是「單一變因」的示範：`training.train()` 一行都沒改。
軸向 B 只換掉損失那一行（ε 預測換成速度回歸）與訓練途中快照的取樣器；
軸向 C 只換掉網路的進出通道（改成 z_ch）與「損失在算之前先把影像編碼成潛碼」。
其餘——資料、訓練迴圈、EMA、批次、學習率、標籤丟棄——全部沿用（§4.4、§4.6）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from genlab import registry
from genlab.config import get_profile, run_marker
from genlab.data import from_uint8, load_split, per_class_subset, to_uint8
from genlab.diffusion.ddim import ddim_sample
from genlab.diffusion.flow import euler_sample
from genlab.diffusion.schedule import NoiseSchedule
from genlab.matrix import ALL_VARIANTS, COMBINATION_MODELS, DIFFUSION_MODELS, PILOT_VARIANTS, PRIMARY_VARIANTS, TRAIN_SEEDS
from genlab.training import SAMPLES_DIR, checkpoint_paths, continuation_provenance, prepare_continuation, train
from genlab.utils import (
    TRAIN_RESULTS_DIR,
    derive_seed,
    metadata_block,
    read_json,
    save_image_grid,
    setup_runtime,
    utc_timestamp,
    write_json,
)


def plan_continuation(model: str, run_name: str, train_seed: int, resume: bool, smoke: bool) -> tuple[bool, dict | None]:
    """接續別的網路訓練的變體（預算探針）要怎麼開始：回傳 (要不要續訓, 出處)。不是那種變體時原樣回傳 `resume`。

    讀的是每一張變體表：只讀 `PILOT_VARIANTS` 的話，Phase 18 的探針會被當成一般的模型、安靜地從頭訓練 384 個 epoch。
    這種變體沒有「從頭訓練」這條路——
    - 自己還沒有續跑點：把 origin 跑完之後的 `_last.pt` 複製過來（origin 沒跑完就丟 FileNotFoundError），然後續訓。
    - 自己已經有續跑點、有加 `--resume`：一般的中斷續跑，出處由呼叫端從上一次的摘要或 origin 重建。
    - 自己已經有續跑點、沒有加 `--resume`：拒絕。`train()` 在沒有 `resume` 時會無視續跑點、用變體的種子從頭開始。
    """
    variant = ALL_VARIANTS.get(model)
    if variant is None or variant.resume_from is None:
        return resume, None
    origin_run = f"smoke_{variant.resume_from}" if smoke else variant.resume_from
    own_last, _ = checkpoint_paths(run_name, train_seed)
    if own_last.exists() and not resume:
        raise SystemExit(f"{model} 已經有續跑點 {own_last}：加 --resume 接著跑，或先刪掉它再從 {variant.resume_from} 重新接續")
    return True, prepare_continuation(run_name, origin_run, train_seed)


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="訓練一個擴散網路")
    # 可選的名字直接由 `matrix` 的四張表組成（見模組說明），不在這裡另列一份：
    # 矩陣加了一個擴散配方，這支腳本自動就能訓練它。
    parser.add_argument(
        "--model", required=True,
        choices=list(DIFFUSION_MODELS) + list(PILOT_VARIANTS) + list(COMBINATION_MODELS) + list(PRIMARY_VARIANTS),
    )
    parser.add_argument("--train-seed", type=int, required=True, choices=list(TRAIN_SEEDS))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    marker = run_marker()
    primary_only = args.model in COMBINATION_MODELS or args.model in PRIMARY_VARIANTS
    if primary_only and not args.smoke and (marker.dataset, marker.study) != ("cifar10", "primary"):
        # 組合配方與 Phase 18 的變體只屬於主資料集目錄（plan.md §3.4）：在別的目錄訓練會多出一份追蹤中的訓練摘要，
        # 而那些目錄的矩陣裡沒有它的格位。
        raise SystemExit(f"{args.model} 只在 runs/cifar10_primary/ 訓練（plan.md §3.4；冒煙測試加 --smoke）")

    start = utc_timestamp()
    # 變體的覆寫（預算探針的 epoch 數、patch 大小）與潛空間 DiT 的 `dit` 區塊在這裡套上；其餘模型原樣回傳。
    profile = registry.config_for(args.model, get_profile(args.smoke))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # smoke 的 checkpoint 必須與正式訓練分開：兩者的網路大小完全不同，
    # 而且 smoke 只跑幾步。共用檔名的話，一次隨手的 --smoke 就會覆寫掉
    # 一次跑了半小時的正式訓練，或讓 --resume 從一個小網路續跑。
    run_name = f"smoke_{args.model}" if args.smoke else args.model

    # 預算探針（plan.md §4.5 的 Phase 11 與 Phase 18 段落）：在載入任何資料之前就決定怎麼開始，接不上就在這裡停。
    resume, resumed_from = plan_continuation(args.model, run_name, args.train_seed, args.resume, args.smoke)
    variant = ALL_VARIANTS.get(args.model)
    continued = variant is not None and variant.resume_from is not None

    # 這個模型是什麼，問登錄表（§4.8）：目標、空間都寫在 spec 裡，不在這裡用名字比對。
    spec = registry.spec(args.model)
    # 軸向 B：目標換成 Flow Matching。它沒有雜訊排程，下面那個 `schedule` 對它是死的
    # （建了但不進損失，代價只是一次極小的建構），設定輸出因此也不印排程那一行——
    # 印出一組不影響任何結果的 β 只會讓紀錄看起來像是它有作用。
    is_flow = spec.objective == "velocity"
    # 軸向 D：骨幹換成 Transformer。目標、取樣器、操作空間全部不動，
    # 所以下面的損失、快照、訓練迴圈一行都不必為它分支；這個旗標只決定設定要印哪一行。
    # 問 spec 而不是比對名字：Phase 17 的 `ddpm_dit_latent`、`fm_dit_latent` 也是 DiT。
    is_dit = spec.backbone == "dit"

    print("=== 設定 ===")
    print(f"argv       : {' '.join(sys.argv)}")
    print(f"model      : {args.model}")
    print(f"train_seed : {args.train_seed}")
    print(f"profile    : {profile.name}")
    print(f"device     : {device}")
    if is_flow:
        print("objective  : flow matching（線性路徑，t ~ U[0,1)，回歸速度 x_1 − x_0，無雜訊排程）")
    else:
        print(f"schedule   : T={profile.schedule.num_timesteps} β∈[{profile.schedule.beta_start:.3g}, {profile.schedule.beta_end:.3g}]")
    print(f"backbone   : {'DiT d=' + str(profile.dit.hidden_size) + ' N=' + str(profile.dit.depth) + ' patch=' + str(profile.dit.patch_size) if is_dit else 'U-Net'}")
    print(f"budget     : {profile.train.epochs} epochs, batch {profile.train.batch_size}, lr {profile.train.lr}")
    print(f"ema decay  : {profile.train.ema_decay}, p_uncond {profile.train.p_uncond}")

    split = load_split("train", device=device)
    if profile.train.train_images is not None:
        # smoke：取一個類別平衡的小子集，而不是前 N 筆——前 N 筆的類別分布是任意的。
        per_class = profile.train.train_images // 10
        split = per_class_subset(split, per_class, seed=args.train_seed)
    print(f"train set  : {len(split)} 張，各類 {split.class_counts()}")

    schedule = NoiseSchedule(profile.schedule, device=device)

    # 軸向 C：擴散跑在自編碼器的潛碼上。網路用**基準的 UNetConfig**，只把進出通道換成
    # z_ch——這正是「只換操作空間」的意思，深度、寬度、注意力位置全部不動（§4.4）；
    # 那個換通道的動作在 `registry.build_network` 裡，evaluate.py 與 figures.py 建的是同一個網路。
    is_latent = spec.space == "latent"
    wrapper = None
    if is_latent:
        # §4.8：三個 axis C 種子共用同一個 `ae_s0`，所以這裡不跟著 train_seed 走。
        wrapper = registry.load_autoencoder(profile, args.smoke, device)
        print(
            f"latent     : {registry.autoencoder_path(args.smoke)}，"
            f"scale_factor {wrapper.scale_factor:.4f}，潛碼 {wrapper.latent_shape}"
        )

    def model_factory() -> torch.nn.Module:
        # §4.5 要求模型在 train() 內部播種之後才建構，所以這裡只是工廠。
        return registry.build_network(args.model, profile)

    # 損失問登錄表：`scripts/train_cost.py` 也從那裡取，量到的訓練成本才是同一個損失的成本。軸向 B 只換掉
    # 「路徑與被回歸的量」這一個分支；軸向 C 每一步重新編碼一次（§4.4 的 on the fly）——先編碼好存起來的話，
    # 每張影像只會有一個固定的後驗樣本，擴散看到的目標分布比真正的後驗窄。
    loss_fn = registry.training_loss_fn(args.model, profile, schedule=schedule, wrapper=wrapper)

    # V9 的訓練途中快照。噪音只抽一次、每個 epoch 重複使用：每次換一批噪音的話，
    # 圖上看到的變化會混著「模型進步了」與「這批噪音本來就比較好畫」兩件事，
    # 而前者正是這張圖唯一想回答的問題。
    snapshot_dir = SAMPLES_DIR / f"{run_name}_s{args.train_seed}"
    snapshot_labels = torch.arange(10, device=device).repeat_interleave(4)
    snapshot_shape = (
        (snapshot_labels.shape[0], *wrapper.latent_shape)
        if is_latent
        else (snapshot_labels.shape[0], *profile.data.image_shape)
    )
    snapshot_noise = torch.randn(
        snapshot_shape,
        generator=torch.Generator(device=device).manual_seed(derive_seed("figure|V9")),
        device=device,
    )

    def snapshot_fn(ema_model, epoch: int) -> None:  # noqa: ANN001
        # 視覺化取樣器：ε 模型是 DDIM-50，Flow Matching 是 Euler-50（§4.10 規則 3）。
        # 兩者的步數與 w 都取自同一組 `profile.figures`，V9 的四張圖才可比。
        common = dict(
            steps=profile.figures.vis_steps,
            w=profile.figures.vis_w,
            generator=torch.Generator(device=device).manual_seed(0),
            device=device,
            x_init=snapshot_noise,
        )
        if is_flow:
            # 這裡的 snapshot_noise 是 x_0（雜訊那一端）而不是 x_T；同一個張量，
            # 只是位在路徑的相反兩端，所以 V9 的四個模型仍然共用同一批噪音。
            images = euler_sample(
                ema_model, tuple(snapshot_noise.shape), snapshot_labels, **common
            )
        else:
            images = ddim_sample(
                ema_model, schedule, tuple(snapshot_noise.shape), snapshot_labels, **common
            )
        # 潛空間的取樣器輸出是潛碼，要先解碼回像素才看得懂（§4.6）。
        if is_latent:
            images = wrapper.decode(images)
        # 走與生成集合相同的量化路徑，快照看到的才是評估實際會用到的那種影像。
        save_image_grid(from_uint8(to_uint8(images)), snapshot_dir / f"epoch_{epoch}.png", nrow=4)

    if resumed_from is not None:
        print(f"continue   : 從 {resumed_from['checkpoint']}（epoch {resumed_from['epoch']}）接著訓練到 {profile.train.epochs} 個 epoch")

    print("\n=== 訓練 ===")
    summary = train(
        snapshot_epochs=profile.figures.snapshot_epochs,
        snapshot_fn=snapshot_fn,
        model_factory=model_factory,
        model_name=run_name,
        train_seed=args.train_seed,
        split=split,
        loss_fn=loss_fn,
        config=profile.train,
        device=device,
        resume=resume,
        # 冒煙模式的逐步日誌放進 smoke/ 子目錄，不與正式網路的日誌混在一起（Phase 9 任務 8）
        log_path=(TRAIN_RESULTS_DIR / "smoke" if args.smoke else TRAIN_RESULTS_DIR) / f"{run_name}_s{args.train_seed}.csv",
    )

    print("\n=== 結果 ===")
    print(f"parameters   : {summary['params']:,}")
    print(f"steps        : {summary['steps']} (預期 {summary['expected_steps']})")
    print(f"final loss   : {summary['final_loss']:.5f}")
    print(f"last epoch   : {summary['last_epoch_mean_loss']:.5f}")
    print(f"total seconds: {summary['total_seconds']:.1f}（不含快照取樣）")
    print(f"loss curve   : {len(summary['loss_curve'])} 點，每 {summary['loss_curve_stride']} 步一點")
    if summary["peak_vram_bytes"] is not None:
        print(f"peak vram    : {summary['peak_vram_bytes'] / 2**30:.2f} GiB")
    print(f"snapshots    : epochs {list(summary['snapshot_epochs'])} → {snapshot_dir}")
    print(f"checkpoint   : {summary['checkpoint']}")

    if args.smoke:
        print("\nsmoke 模式：不寫入結果 JSON")
        return 0

    payload = {
        "model": args.model,
        "train_seed": args.train_seed,
        **summary,
        "metadata": metadata_block(
            start_timestamp=start,
            config=profile,
            seeds={"train": args.train_seed},
            checkpoint=summary["checkpoint"],
        ),
    }
    if continued:
        # 接續續訓的出處：`total_seconds` 含 origin 的 epoch，`epoch_seconds` 只含這次執行的（plan.md §4.5）。
        # 中斷後以 --resume 接著跑的那一次，沿用上一次摘要記下的出處；第一次接續就被中斷時還沒有摘要，
        # 出處從 origin 跑完之後不再改變的 `_last.pt` 重建（CHANGELOG 2026-09-17-04）。
        previous = registry.train_summary_path(args.model, args.train_seed)
        if resumed_from is None and previous.exists():
            resumed_from = read_json(previous).get("resumed_from")
        if resumed_from is None:
            origin_run = f"smoke_{variant.resume_from}" if args.smoke else variant.resume_from
            resumed_from = continuation_provenance(origin_run, args.train_seed, run_name=run_name)
        payload["resumed_from"] = resumed_from
    out = registry.train_summary_path(args.model, args.train_seed)
    write_json(out, payload, overwrite=True)
    print(f"已寫入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
