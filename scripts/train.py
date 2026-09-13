# 訓練一個擴散網路（plan.md §4.5、§5 Phase 1 任務 4）。
"""四個模型共用這一支腳本。

四個模型都在：基準 `ddpm_unet_pixel`、Flow Matching 的 `fm_unet_pixel`、
潛空間的 `ddpm_unet_latent`、DiT 骨幹的 `ddpm_dit_pixel`。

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

from genlab.config import get_profile, replace
from genlab.data import from_uint8, load_split, per_class_subset, to_uint8
from genlab.diffusion.cfg import drop_labels
from genlab.diffusion.ddim import ddim_sample
from genlab.diffusion.ddpm import ddpm_loss
from genlab.diffusion.flow import euler_sample, flow_loss
from genlab.diffusion.latent import latent_loss_fn, load_latent_wrapper
from genlab.diffusion.schedule import NoiseSchedule
from genlab.matrix import DIFFUSION_MODELS
from genlab.nn.dit import DiT
from genlab.nn.unet import UNet
from genlab.training import CHECKPOINT_DIR, SAMPLES_DIR, train
from genlab.utils import (
    TRAIN_RESULTS_DIR,
    derive_seed,
    metadata_block,
    save_image_grid,
    setup_runtime,
    utc_timestamp,
    write_json,
)



def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="訓練一個擴散網路")
    # 這支只訓練四個擴散網路；Phase 8 的 VAE 與 GAN 各有自己的腳本（train_vae.py、train_gan.py）。
    parser.add_argument("--model", required=True, choices=list(DIFFUSION_MODELS))
    parser.add_argument("--train-seed", type=int, required=True, choices=[0, 1, 2])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    start = utc_timestamp()
    profile = get_profile(args.smoke)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # smoke 的 checkpoint 必須與正式訓練分開：兩者的網路大小完全不同，
    # 而且 smoke 只跑幾步。共用檔名的話，一次隨手的 --smoke 就會覆寫掉
    # 一次跑了半小時的正式訓練，或讓 --resume 從一個小網路續跑。
    run_name = f"smoke_{args.model}" if args.smoke else args.model

    # 軸向 B：目標換成 Flow Matching。它沒有雜訊排程，下面那個 `schedule` 對它是死的
    # （建了但不進損失，代價只是一次極小的建構），設定輸出因此也不印排程那一行——
    # 印出一組不影響任何結果的 β 只會讓紀錄看起來像是它有作用。
    is_flow = args.model == "fm_unet_pixel"
    # 軸向 D：骨幹換成 Transformer。目標、取樣器、操作空間全部不動，
    # 所以下面的損失、快照、訓練迴圈一行都不必為它分支。
    is_dit = args.model == "ddpm_dit_pixel"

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
    print(f"backbone   : {'DiT d=' + str(profile.dit.hidden_size) + ' N=' + str(profile.dit.depth) if is_dit else 'U-Net'}")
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
    # z_ch——這正是「只換操作空間」的意思，深度、寬度、注意力位置全部不動（§4.4）。
    is_latent = args.model == "ddpm_unet_latent"
    wrapper = None
    unet_config = profile.unet
    if is_latent:
        # §4.8：三個 axis C 種子共用同一個 `ae_s0`，所以這裡不跟著 train_seed 走。
        ae_path = CHECKPOINT_DIR / ("smoke_ae_s0.pt" if args.smoke else "ae_s0.pt")
        if not ae_path.exists():
            raise FileNotFoundError(f"缺少 {ae_path}；請先跑 scripts/train_ae.py")
        wrapper = load_latent_wrapper(ae_path, profile.ae, device)
        z_ch = profile.ae.z_channels
        unet_config = replace(profile.unet, in_channels=z_ch, out_channels=z_ch)
        print(f"latent     : {ae_path}，scale_factor {wrapper.scale_factor:.4f}，潛碼 {wrapper.latent_shape}")

    def model_factory() -> torch.nn.Module:
        # §4.5 要求模型在 train() 內部播種之後才建構，所以這裡只是工廠。
        return DiT(profile.dit) if is_dit else UNet(unet_config)

    p_uncond = profile.train.p_uncond
    # null token 的索引只看設定，不需要先建一個模型出來問它——
    # 模型必須在 train() 內部播種之後才建構，初始化才由訓練種子決定。
    null_index = profile.unet.num_classes

    def pixel_loss_fn(net, images, labels, generator):  # noqa: ANN001
        # 標籤丟棄用的是同一個 generator，所以它也由訓練種子決定（§2.3 第 3 條）。
        dropped = drop_labels(labels, p_uncond, null_index, generator)
        # 軸向 B 換掉的就是這一個分支：路徑與被回歸的量不同，其餘（丟棄的機率、
        # generator 的用法、抽樣的順序）完全相同。§1.2 的「單一變因」在程式上長這樣。
        if is_flow:
            return flow_loss(net, images, dropped, generator)
        return ddpm_loss(net, images, dropped, schedule, generator)

    # 潛空間的損失每一步都重新編碼一次（§4.4 的 on the fly）：先編碼好存起來的話，
    # 每張影像只會有一個固定的後驗樣本，擴散看到的目標分布比真正的後驗窄。
    loss_fn = (
        latent_loss_fn(wrapper, schedule, ddpm_loss, p_uncond, null_index)
        if is_latent
        else pixel_loss_fn
    )

    # V9 的訓練途中快照。噪音只抽一次、每個 epoch 重複使用：每次換一批噪音的話，
    # 圖上看到的變化會混著「模型進步了」與「這批噪音本來就比較好畫」兩件事，
    # 而前者正是這張圖唯一想回答的問題。
    snapshot_dir = SAMPLES_DIR / f"{run_name}_s{args.train_seed}"
    snapshot_labels = torch.arange(10, device=device).repeat_interleave(4)
    snapshot_shape = (
        (snapshot_labels.shape[0], *wrapper.latent_shape)
        if is_latent
        else (snapshot_labels.shape[0], profile.unet.in_channels, 28, 28)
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
        resume=args.resume,
        log_path=TRAIN_RESULTS_DIR / f"{run_name}_s{args.train_seed}.csv",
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
    out = TRAIN_RESULTS_DIR / f"{args.model}_s{args.train_seed}.json"
    write_json(out, payload, overwrite=True)
    print(f"已寫入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
