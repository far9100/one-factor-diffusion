# 評估一個矩陣格位：缺就生成 → 評估 → 寫 cell JSON（plan.md §3.4、§4.7、§5 Phase 2 任務 2）。
"""一個 cell id 進去，一份 §4.8 的結果 JSON 出來。

生成與評估合在同一支腳本，是因為兩者共用同一組推導種子：`gen_seed` 決定那批噪音、
`tstr_seed` 決定 TSTR 分類器的初始化，兩者都由 cell id 推得（§4.8）。分成兩支的話，
「這份結果對應哪一批影像」就得靠人去對，而 §2.3 第 1 條要求每個數字都能追溯回它的參數。

生成集合會留在 `generated/`（不入版控）：同一批影像要同時餵給 TSTR、TRTS、特徵空間
與記憶化四個指標，重生成一次不只浪費時間，還會讓四個指標看的不是同一批影像。

模型怎麼建、從哪裡載、在哪個空間取樣、用哪個取樣器，全部問 `genlab.registry`；
這支腳本裡沒有任何 `if model == ...` 的分支：模型之間的差別只寫在登錄表一處。`--ablation` 把輸出改到
`results/phase8/ablation/cells/`，而且只接受消融矩陣裡的格位（只有 MNIST 有消融矩陣）；沒有旗標則只接受主矩陣的格位。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from genlab import registry
from genlab.config import get_profile
from genlab.data import load_split
from genlab.diffusion.schedule import NoiseSchedule
from genlab.eval.classifier_metrics import load_judge
from genlab.eval.efficiency import count_gflops, efficiency_report, parameter_count
from genlab.eval.report import evaluate_generated_set
from genlab.generate import (
    generate_set,
    generated_is_stale,
    generated_paths,
    generated_root,
    load_generated,
    save_generated,
)
from genlab.matrix import Cell, build_ablation_matrix, build_matrix, parse_cell_id
from genlab.training import CHECKPOINT_DIR
from genlab.utils import (
    ABLATION_CELLS_DIR,
    CELLS_DIR,
    TRAIN_RESULTS_DIR,
    metadata_block,
    read_json,
    setup_runtime,
    utc_timestamp,
    write_json,
)


def build_sampler(cell: Cell, model, schedule: NoiseSchedule):
    """擴散格位的取樣器（薄包裝，保留給測試與冒煙測試的介面）；完整的分派在 `registry.build_sampler`。"""
    return registry.diffusion_sampler(cell, model, schedule)


def ensure_generated(
    cell: Cell, loaded: registry.LoadedModel, schedule, profile, device, fit_split
) -> tuple:
    """生成集合缺了或過期就重生成，否則直接讀回（§2.4 第 3 條）。回傳 (Split, generation 區塊, 擬合紀錄)。"""
    root = generated_root(profile.smoke)
    pt_path, json_path = generated_paths(cell.cell_id, root=root)
    if pt_path.exists() and json_path.exists() and not generated_is_stale(cell.cell_id, root=root):
        print(f"沿用既有的生成集合 {pt_path}")
        sidecar = read_json(json_path)
        return load_generated(cell.cell_id, root=root), sidecar["generation"], sidecar.get("fit")

    if pt_path.exists():
        print(f"{pt_path} 的 git_commit 與現況不符，重新生成")

    total = profile.evaluation.images_per_class * 10
    print(f"生成 {total} 張……")

    def report(done: int, count: int, seconds: float) -> None:
        # 逐批回報：軸向 D 的 ancestral-1000 要跑一個多小時，
        # 中途沒有輸出的話沒辦法分辨「還在跑」與「卡住了」。
        rate = seconds / max(done, 1)
        print(f"  {done}/{count}　{seconds:.0f} 秒　預估總計 {rate * count:.0f} 秒")

    build = registry.build_sampler(cell, loaded, schedule, device=device, fit_split=fit_split)
    if build.fit is not None:
        print(f"  事後密度：{build.fit['kind']}，種子 {build.fit['seed']}（{build.fit['seed_key']}）")
    images, labels, generation = generate_set(
        build.sampler,
        on_batch=report,
        # 取樣器在自己的空間裡跑（潛碼、d_z 維的 z、生成器的 z），`to_pixels` 負責變成像素
        # （潛空間：unscale + decode；sigmoid 模型：[0, 1] → [−1, 1]）；clamp 與 uint8 量化
        # 仍然只在 `generate_set` 對像素做一次（§4.6）。
        sample_shape=registry.sample_shape(loaded),
        to_pixels=registry.pixel_transform(loaded),
        n_per_class=profile.evaluation.images_per_class,
        batch_size=profile.evaluation.generation_batch,
        gen_seed=cell.gen_seed,
        w=cell.value,
        device=device,
    )
    print(
        f"  {generation['generation_seconds']:.1f} 秒"
        f"（每張 {generation['generation_seconds_per_image'] * 1000:.2f} ms）"
        f"，截斷比例 {generation['clip_fraction']:.4f}，最大絕對值 {generation['max_abs']:.3f}"
    )
    conditional = loaded.spec.is_conditional(cell.sampler)
    save_generated(
        cell.cell_id,
        images,
        labels,
        metadata=metadata_block(
            start_timestamp=utc_timestamp(),
            config=loaded.profile,
            seeds={
                "train": cell.train_seed, "gen": cell.gen_seed, "tstr": cell.tstr_seed,
                "fit": build.fit["seed"] if build.fit else None,
            },
            checkpoint=str(registry.checkpoint_path(cell.model, cell.train_seed, profile.smoke)),
        ),
        generation=generation,
        root=root,
        extra={
            "knob": {"name": cell.knob, "value": cell.knob_value_json, "text": cell.cell_id.split("-")[2]},
            "conditional": conditional,
            # gauss／gmm 的樣本與 prior 的不配對（不同的亂數路徑，§4.6）
            "paired_across_knob": cell.sampler not in ("gauss", "gmm"),
            "fit": build.fit,
        },
    )
    return load_generated(cell.cell_id, root=root), generation, build.fit


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="評估一個矩陣格位")
    parser.add_argument("--cell", required=True, help="例如 ddpm_unet_pixel-ddim50-w2.0-s0")
    parser.add_argument("--ablation", action="store_true", help="消融格位：寫到 results/phase8/ablation/cells/")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cell = parse_cell_id(args.cell)

    start = utc_timestamp()
    base_profile = get_profile(args.smoke)
    # 消融格位與主矩陣格位分屬兩個目錄，而且互不接受：把一個變體的格位寫進 results/cells/
    # 會讓主表多一列沒人要的東西，而且在永不覆寫的規則下之後也拿不掉。
    in_main = cell.cell_id in {c.cell_id for c in build_matrix(base_profile.evaluation)}
    in_ablation = cell.cell_id in {c.cell_id for c in build_ablation_matrix(base_profile.evaluation)}
    if args.ablation and not in_ablation:
        raise SystemExit(f"{cell.cell_id} 不在 §6 的消融矩陣裡；主矩陣的格位不要加 --ablation")
    if not args.ablation and not in_main:
        hint = "（它是消融格位，要加 --ablation）" if in_ablation else ""
        raise SystemExit(f"{cell.cell_id} 不在 §6 的主矩陣裡{hint}")
    out_dir = ABLATION_CELLS_DIR if args.ablation else CELLS_DIR

    if base_profile.evaluation.mem_hist_max is None:
        # 記憶化直方圖的上界要在第一格之前依規則固定（plan.md §4.7 第 7 項）：分箱一旦用過就不能再換，
        # 否則不同格位的直方圖落在不同的分箱上，彼此無法比較。
        raise SystemExit(
            "mem_hist_max 還沒訂：先跑 reference.py --sanity，把 metric_sanity.json 的 mem_hist_max_rule.value "
            "寫進 config.CIFAR10_MEM_HIST_MAX（一個 commit），再評估格位"
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 變體的覆寫在這裡套進 profile；寫進格位 JSON 的設定因此就是這一格實際用的設定。
    profile = registry.config_for(cell.model, base_profile)
    schedule = NoiseSchedule(profile.schedule, device=device)

    print("=== 設定 ===")
    print(f"argv    : {' '.join(sys.argv)}")
    print(f"cell    : {cell.cell_id}  （軸向 {cell.axis}，旋鈕 {cell.knob} = {cell.value:g}，NFE {cell.nfe}）")
    print(f"seeds   : train {cell.train_seed}, gen {cell.gen_seed}, tstr {cell.tstr_seed}")
    print(f"profile : {profile.name}" + ("（變體設定已套用）" if profile is not base_profile else ""))
    print(f"device  : {device}")
    print(f"output  : {out_dir}")

    # 模型與（軸向 C、C-link 的）自編碼器都由登錄表載入；缺 checkpoint 就在這裡停下。
    loaded = registry.load_trained(cell.model, cell.train_seed, profile, device, args.smoke)
    if loaded.wrapper is not None:
        print(f"latent  : {registry.autoencoder_path(args.smoke)}，scale_factor {loaded.wrapper.scale_factor:.4f}")

    print("\n=== 生成 ===")
    real_train = load_split("train", device=device)
    generated, generation, fit = ensure_generated(cell, loaded, schedule, profile, device, real_train)

    print("\n=== 評估 ===")
    judge = load_judge(profile.classifier, CHECKPOINT_DIR / "judge.pt", device)
    real_test = load_split("test", device=device)

    train_json = registry.train_summary_path(cell.model, cell.train_seed)
    train_seconds = read_json(train_json)["total_seconds"] if train_json and train_json.exists() else None

    # 自編碼器的四個額外欄位（§4.7 第 5 項）：軸向 C 與 C-link 都填。解碼器的 FLOPs 分開記，
    # 而且它**每張影像只跑一次**，不隨 NFE 放大——擴散在潛空間走 NFE 步（祖先取樣是 1000），解碼只發生在最後。
    # 把它併進 gflops_forward 會讓解碼器的成本被多算 NFE 倍。
    ae_fields: dict = {}
    if loaded.wrapper is not None:
        ae_json = TRAIN_RESULTS_DIR / "ae_s0.json"
        decoder = loaded.wrapper.autoencoder.decoder
        latent_probe = torch.zeros(1, *loaded.wrapper.latent_shape, device=device)
        ae_fields = {
            "params_ae": parameter_count(loaded.wrapper.autoencoder),
            "params_decoder": parameter_count(decoder),
            "gflops_decoder": count_gflops(lambda: decoder(latent_probe)),
            "ae_train_seconds": read_json(ae_json)["ae_train_seconds"] if ae_json.exists() else None,
        }

    efficiency = efficiency_report(
        # 一次前向的模型記的是取樣網路（VAE 的解碼器、G、自編碼器的解碼器）；擴散記擴散網路。
        params=registry.sampling_params(loaded),
        gflops_forward=registry.probe_gflops(loaded, device),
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
            seeds={
                "train": cell.train_seed, "gen": cell.gen_seed, "tstr": cell.tstr_seed,
                "fit": fit["seed"] if fit else None,
            },
            checkpoint=str(registry.checkpoint_path(cell.model, cell.train_seed, args.smoke)),
            generated_file=str(generated_paths(cell.cell_id, root=generated_root(profile.smoke))[0]),
        ),
        conditional=loaded.spec.is_conditional(cell.sampler),
    )

    print("\n=== 結果 ===")
    print(f"valid     : {report['valid']}")
    if report["tstr"] is not None:
        print(f"TSTR      : {report['tstr']['accuracy']:.4f}  （訓練集上 {report['tstr']['train_accuracy']:.4f}）")
        print(f"TRTS      : {report['trts']['accuracy']:.4f}  （{len(report['trts']['errors'])} 筆錯誤記錄）")
    else:
        print("TSTR/TRTS : 無條件格位，不定義（逐類 PRDC 以 judge 的預測分類）")
    print(f"FD        : {report['features']['fd']:.4f}")
    print(f"density   : {report['features']['prdc']['density']:.4f}")
    print(f"coverage  : {report['features']['prdc']['coverage']:.4f}")
    print(f"mem_rate  : {report['memorization']['mem_rate']:.4f}  （τ = {report['memorization']['tau']:.4f}）")
    print(f"gen 秒數  : {efficiency['gen_seconds']:.1f}")

    if args.smoke:
        print("\nsmoke 模式：不寫入結果 JSON")
        return 0

    out = out_dir / f"{cell.cell_id}.json"
    write_json(out, report)
    print(f"\n已寫入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
