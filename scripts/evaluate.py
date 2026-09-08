# 評估一個矩陣格位：缺就生成 → 評估 → 寫 cell JSON（plan.md §3.4、§4.7、§5 Phase 2 任務 2）。
"""一個 cell id 進去，一份 §4.8 的結果 JSON 出來。

生成與評估合在同一支腳本，是因為兩者共用同一組推導種子：`gen_seed` 決定那批噪音、
`tstr_seed` 決定 TSTR 分類器的初始化，兩者都由 cell id 推得（§4.8）。分成兩支的話，
「這份結果對應哪一批影像」就得靠人去對，而 §2.3 第 1 條要求每個數字都能追溯回它的參數。

生成集合會留在 `generated/`（不入版控）：同一批影像要同時餵給 TSTR、TRTS、特徵空間
與記憶化四個指標，重生成一次不只浪費時間，還會讓四個指標看的不是同一批影像。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from genlab.config import get_profile, replace
from genlab.data import load_split
from genlab.diffusion.ddim import ddim_sample
from genlab.diffusion.ddpm import ancestral_sample
from genlab.diffusion.flow import euler_sample
from genlab.diffusion.latent import load_latent_wrapper
from genlab.diffusion.schedule import NoiseSchedule
from genlab.eval.classifier_metrics import load_judge
from genlab.eval.efficiency import (
    count_gflops,
    efficiency_report,
    forward_gflops,
    parameter_count,
)
from genlab.eval.report import evaluate_generated_set
from genlab.generate import (
    GENERATED_DIR,
    generate_set,
    generated_is_stale,
    generated_paths,
    load_generated,
    save_generated,
)
from genlab.matrix import Cell, parse_cell_id
from genlab.nn.dit import DiT
from genlab.nn.unet import UNet
from genlab.training import CHECKPOINT_DIR, load_ema_model
from genlab.utils import metadata_block, read_json, setup_runtime, utc_timestamp, write_json

CELLS_DIR = Path("results/cells")
TRAIN_RESULTS_DIR = Path("results/train")


def build_sampler(cell: Cell, model, schedule: NoiseSchedule):
    """把取樣器包成 `generate.SamplerFn` 的形狀。

    `ancestral_sample` 與 `ddim_sample` 都多了 `model` 與 `schedule` 兩個位置引數，
    DDIM 還多一個必填的 `steps`，所以都不能直接當 `SamplerFn` 用。閉包把它們補上。
    `euler_sample` 只多一個 `model`——Flow Matching 沒有雜訊排程（§4.6），
    所以這裡收下的 `schedule` 對軸向 B 完全用不到。

    **`steps` 一定要從 cell 傳進來**：漏掉的話 DDIM 會沿用預設值，
    `ddim{10,20,50,100}` 四格就全部變成同一個設定，而四份結果看起來都很正常；
    `euler{10,20,50,100}` 同理。
    """
    if cell.sampler == "ancestral":
        if cell.steps != schedule.num_timesteps:
            raise ValueError(
                f"祖先取樣會走完全部 T = {schedule.num_timesteps} 步（§4.6），"
                f"但 cell 指定 {cell.steps} 步"
            )

        def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
            return ancestral_sample(
                model, schedule, shape, labels, w=w, generator=generator, device=device
            )

    elif cell.sampler == "ddim":

        def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
            return ddim_sample(
                model, schedule, shape, labels,
                steps=cell.steps, w=w, generator=generator, device=device,
            )

    elif cell.sampler == "euler":

        def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
            return euler_sample(
                model, shape, labels,
                steps=cell.steps, w=w, generator=generator, device=device,
            )

    else:
        raise NotImplementedError(f"取樣器 {cell.sampler} 不在 §4.6 的三個取樣器裡")
    return sampler


def generated_root(smoke: bool) -> Path:
    """冒煙模式的生成集合存到子目錄，不能與正式的混在一起。

    冒煙 profile 的 `step_grid` 是 (10,)，所以它產生的 cell id 正好是
    `ddpm_unet_pixel-ddim10-w2.0-s0` 與 `fm_unet_pixel-euler10-w2.0-s0`——
    兩個都是真實的矩陣格位。共用一個目錄的話，隨手一次 `--smoke` 會把 10,000 張
    正式影像換成 100 張，而且**不會有任何錯誤訊息**：結果 JSON 受保護（smoke 不寫），
    所以表格仍然正確，只有 V1／V2／V12 會安靜地改用那 100 張。
    `-09` 為 checkpoint 修過同一個陷阱，這裡是它漏掉的另一半。
    """
    return GENERATED_DIR / "smoke" if smoke else GENERATED_DIR


def ensure_generated(cell: Cell, model, schedule, profile, device, wrapper=None) -> tuple:
    """生成集合缺了或過期就重生成，否則直接讀回（§2.4 第 3 條）。"""
    root = generated_root(profile.smoke)
    pt_path, json_path = generated_paths(cell.cell_id, root=root)
    if pt_path.exists() and json_path.exists() and not generated_is_stale(cell.cell_id, root=root):
        print(f"沿用既有的生成集合 {pt_path}")
        sidecar = read_json(json_path)
        return load_generated(cell.cell_id, root=root), sidecar["generation"]

    if pt_path.exists():
        print(f"{pt_path} 的 git_commit 與現況不符，重新生成")

    total = profile.evaluation.images_per_class * 10
    print(f"生成 {total} 張……")

    def report(done: int, count: int, seconds: float) -> None:
        # 逐批回報：軸向 D 的 ancestral-1000 要跑一個多小時，
        # 中途沒有輸出的話沒辦法分辨「還在跑」與「卡住了」。
        rate = seconds / max(done, 1)
        print(f"  {done}/{count}　{seconds:.0f} 秒　預估總計 {rate * count:.0f} 秒")

    images, labels, generation = generate_set(
        build_sampler(cell, model, schedule),
        on_batch=report,
        # 潛空間的取樣器在 (4, 7, 7) 上跑，`to_pixels` 負責 unscale 加 decode；
        # clamp 與 uint8 量化仍然只在 `generate_set` 對**解碼後的像素**做一次（§4.6）。
        sample_shape=wrapper.latent_shape if wrapper else (profile.unet.in_channels, 28, 28),
        to_pixels=wrapper.decode if wrapper else None,
        n_per_class=profile.evaluation.images_per_class,
        batch_size=profile.evaluation.generation_batch,
        gen_seed=cell.gen_seed,
        w=cell.w,
        device=device,
    )
    print(
        f"  {generation['generation_seconds']:.1f} 秒"
        f"（每張 {generation['generation_seconds_per_image'] * 1000:.2f} ms）"
        f"，截斷比例 {generation['clip_fraction']:.4f}，最大絕對值 {generation['max_abs']:.3f}"
    )
    save_generated(
        cell.cell_id,
        images,
        labels,
        metadata=metadata_block(
            start_timestamp=utc_timestamp(),
            config=profile,
            seeds={"train": cell.train_seed, "gen": cell.gen_seed, "tstr": cell.tstr_seed},
            checkpoint=str(CHECKPOINT_DIR / f"{cell.model}_s{cell.train_seed}.pt"),
        ),
        generation=generation,
        root=root,
    )
    return load_generated(cell.cell_id, root=root), generation


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="評估一個矩陣格位")
    parser.add_argument("--cell", required=True, help="例如 ddpm_unet_pixel-ddim50-w2.0-s0")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cell = parse_cell_id(args.cell)

    start = utc_timestamp()
    profile = get_profile(args.smoke)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    schedule = NoiseSchedule(profile.schedule, device=device)

    print("=== 設定 ===")
    print(f"argv    : {' '.join(sys.argv)}")
    print(f"cell    : {cell.cell_id}  （軸向 {cell.axis}，NFE {cell.nfe}）")
    print(f"seeds   : train {cell.train_seed}, gen {cell.gen_seed}, tstr {cell.tstr_seed}")
    print(f"profile : {profile.name}")
    print(f"device  : {device}")

    # smoke 的 checkpoint 與正式訓練分開存（見 `scripts/train.py`），這裡跟著同一個慣例。
    prefix = "smoke_" if args.smoke else ""
    checkpoint = CHECKPOINT_DIR / f"{prefix}{cell.model}_s{cell.train_seed}.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"缺少 {checkpoint}；請先訓練該模型")
    # 軸向 C：先載入自編碼器，擴散網路的進出通道換成 z_ch（§4.4）。
    # §4.8：三個 axis C 種子共用同一個 ae_s0。
    wrapper = None
    unet_config = profile.unet
    if cell.model == "ddpm_unet_latent":
        ae_path = CHECKPOINT_DIR / f"{prefix}ae_s0.pt"
        if not ae_path.exists():
            raise FileNotFoundError(f"缺少 {ae_path}；請先跑 scripts/train_ae.py")
        wrapper = load_latent_wrapper(ae_path, profile.ae, device)
        z_ch = profile.ae.z_channels
        unet_config = replace(profile.unet, in_channels=z_ch, out_channels=z_ch)
        print(f"latent    : {ae_path}，scale_factor {wrapper.scale_factor:.4f}")

    # 軸向 D 換的只有骨幹：同一個 checkpoint 格式、同一個 EMA、同一個介面。
    network = DiT(profile.dit) if cell.model == "ddpm_dit_pixel" else UNet(unet_config)
    model = load_ema_model(network, checkpoint, device)

    print("\n=== 生成 ===")
    generated, generation = ensure_generated(cell, model, schedule, profile, device, wrapper)

    print("\n=== 評估 ===")
    judge = load_judge(profile.classifier, CHECKPOINT_DIR / "judge.pt", device)
    real_train = load_split("train", device=device)
    real_test = load_split("test", device=device)

    train_json = TRAIN_RESULTS_DIR / f"{cell.model}_s{cell.train_seed}.json"
    train_seconds = read_json(train_json)["total_seconds"] if train_json.exists() else None

    # 軸向 C 的四個額外欄位（§4.7 第 5 項）。解碼器的 FLOPs 分開記，而且它**每張影像只跑一次**，
    # 不隨 NFE 放大——擴散在潛空間走 1000 步，解碼只發生在最後。把它併進 gflops_forward
    # 會讓每張影像的總成本被高估 1000 倍。
    ae_fields: dict = {}
    if wrapper is not None:
        ae_json = TRAIN_RESULTS_DIR / "ae_s0.json"
        decoder = wrapper.autoencoder.decoder
        latent_probe = torch.zeros(1, *wrapper.latent_shape, device=device)
        ae_fields = {
            "params_ae": parameter_count(wrapper.autoencoder),
            "params_decoder": parameter_count(decoder),
            "gflops_decoder": count_gflops(lambda: decoder(latent_probe)),
            "ae_train_seconds": (
                read_json(ae_json)["ae_train_seconds"] if ae_json.exists() else None
            ),
        }

    # 擴散網路的單次前向要在它**實際跑的形狀**上量：像素是 (1, 28, 28)，潛空間是 (4, 7, 7)。
    # 用錯形狀不會報錯，只會讓軸向 C 的成本看起來和基準一樣。
    forward_shape = wrapper.latent_shape if wrapper else (profile.unet.in_channels, 28, 28)

    efficiency = efficiency_report(
        params=parameter_count(model),
        gflops_forward=forward_gflops(model, forward_shape),
        nfe=cell.nfe,
        train_seconds=train_seconds,
        gen_seconds=generation["generation_seconds"],
        gen_seconds_per_image=generation["generation_seconds_per_image"],
        **ae_fields,
    )

    report = evaluate_generated_set(
        cell,
        generated,
        generation=generation,
        judge=judge,
        real_train=real_train,
        real_test=real_test,
        profile=profile,
        efficiency=efficiency,
        metadata=metadata_block(
            start_timestamp=start,
            config=profile,
            seeds={"train": cell.train_seed, "gen": cell.gen_seed, "tstr": cell.tstr_seed},
            checkpoint=str(checkpoint),
            generated_file=str(generated_paths(cell.cell_id, root=generated_root(profile.smoke))[0]),
        ),
    )

    print("\n=== 結果 ===")
    print(f"valid     : {report['valid']}")
    print(f"TSTR      : {report['tstr']['accuracy']:.4f}  （訓練集上 {report['tstr']['train_accuracy']:.4f}）")
    print(f"TRTS      : {report['trts']['accuracy']:.4f}  （{len(report['trts']['errors'])} 筆錯誤記錄）")
    print(f"FD        : {report['features']['fd']:.4f}")
    print(f"density   : {report['features']['prdc']['density']:.4f}")
    print(f"coverage  : {report['features']['prdc']['coverage']:.4f}")
    print(f"mem_rate  : {report['memorization']['mem_rate']:.4f}  （τ = {report['memorization']['tau']:.4f}）")
    print(f"gen 秒數  : {efficiency['gen_seconds']:.1f}")

    if args.smoke:
        print("\nsmoke 模式：不寫入結果 JSON")
        return 0

    out = CELLS_DIR / f"{cell.cell_id}.json"
    write_json(out, report)
    print(f"\n已寫入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
