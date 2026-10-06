#!/usr/bin/env bash
# 從乾淨的 clone 重現專案（plan.md §3.4、§5 Phase 7 任務 2）：不帶 --dataset 重現 MNIST，CIFAR-10 的三個執行目錄各用 --dataset 重現。
#
# MNIST 的階段（依序）：env → reference → ae → train → baselines → matrix → ablation → robustness → train_cost → figures → aggregate
#   bash scripts/reproduce.sh               # MNIST 從頭跑到尾
#   bash scripts/reproduce.sh --dry-run     # 只列出各階段的指令與估時，不執行
#   bash scripts/reproduce.sh --from train  # 從某個階段接著跑到最後
#   bash scripts/reproduce.sh --dataset cifar10 [--dry-run] [--from STAGE]      # Phase 11 的先導，在 runs/cifar10/ 裡跑
#   bash scripts/reproduce.sh --dataset cifar10_b2 [--dry-run] [--from STAGE]      # Phase 12 的三種子研究，在 runs/cifar10_b2/ 裡跑
#   bash scripts/reproduce.sh --dataset cifar10_primary [--dry-run] [--from STAGE] # Phase 13：CIFAR-10 當主資料集，在 runs/cifar10_primary/ 裡跑
#
# 本檔不含任何計算，只是 §3.4 那些指令的固定順序。續跑的語意沿用各腳本自己的：
# run_matrix.py 跳過已有 JSON 的格位（§2.4 第 3 條，永不覆寫）；train.py、train_vae.py 與
# train_gan.py 在最終 checkpoint 與訓練摘要都在時由本檔跳過、只有 _last.pt 時以 --resume 續訓；
# 似然 JSON 已存在就跳過（它們也永不覆寫）；reference、自編碼器與 model_report 每次都重跑並
# 覆寫自己的 JSON（它們是參考值，不是格位結果）。
# 要從零重現矩陣，得先在一個說明理由的 commit 裡刪掉 results/cells/ 與 generated/。
# Phase 8（§5）加了兩個階段：baselines 在 train 之後訓練 E、F、F0 的三種子並算 E 的似然；
# ablation 在 matrix 之後訓練 §6 的變體網路、算 E-lik 的似然（k = 100）並跑消融矩陣。
# Phase 9 加了 robustness（§4.7 第 6 項）：訓練 ae_s1、兩個穩健性 judge 與像素 PCA，在五個特徵空間裡重打分兩個矩陣的
# 生成集合（只讀集合、不生成、不覆寫），最後比對協定 judge 的紀錄與 cell JSON。
# Phase 10 加了 train_cost（§4.7 第 5 項）：每個有訓練的配方的訓練 FLOPs 與受控短跑，只量缺的紀錄；
# 短跑前後各量一次錨點，錨點沒過就不寫量測紀錄。
# Phase 11 加了 --dataset cifar10（plan.md §3.2、§3.4）：先導的七個階段 env → reference → ae → train → matrix → figures → aggregate，
# 工作目錄換成 runs/cifar10/（標記檔決定資料集），GENLAB_DATASET=cifar10 讓在錯的目錄裡執行的腳本直接失敗；
# 訓練是種子 0 的六個網路與三個預算探針，探針從前一個網路的 _last.pt 接著訓練（§4.5）。
# Phase 12 加了 --dataset cifar10_b2（plan.md §3.2、§4.9）：同樣七個階段，工作目錄換成 runs/cifar10_b2/，
# 資料集仍是 CIFAR-10，差別在標記檔的 study=main 與 budget_multiplier=2 —— 六個配方 × 三個種子、沒有預算探針，
# 矩陣是 150 格。judge 與參考值是從先導目錄複製過來的（§4.9），這個階段重跑會用同樣的種子重新產生它們。
# Phase 13 加了 --dataset cifar10_primary（plan.md §3.2、§4.9 Phase 13）：同樣七個階段，工作目錄換成 runs/cifar10_primary/，
# 標記檔的 study=primary、budget_multiplier=4；judge 與每一份參考值在那個目錄重訓、重算，judge 的門檻與自編碼器的
# 重建閘門會讓腳本以非零結束；train 在 Phase 13 只有基準的三個種子，矩陣是 12 格。
# Phase 14 在同一個目錄加上 Flow Matching 與 DiT：train 是三個配方 × 三個種子，矩陣是 36 格。
# Phase 15 再加潛空間、VAE 與 GAN：train 是六個配方 × 三個種子（PRIMARY_RUNS），矩陣是 54 格；潛空間的網路要用 ae 階段的 ae_s0.pt。
# Phase 16 不訓練新的網路：矩陣補上 w、步數與旋鈕的網格，共 156 格，train 階段不變。
# Phase 18 加三個變體（matrix.PRIMARY_VARIANTS）：patch 2 的潛空間 DiT 三個種子，兩個預算探針只有種子 0，接著它們的 origin 訓練。
set -euo pipefail
cd "$(dirname "$0")/.."
# Windows 上 Python 被導向管線時預設用 ANSI 代碼頁寫 stdout，中文會變成另一種編碼；
# 統一成 UTF-8，本檔的估時輸出與各腳本的中文才會在同一條管線裡可讀。
export PYTHONUTF8=1

MNIST_STAGES=(env reference ae train baselines matrix ablation robustness train_cost figures aggregate)
PILOT_STAGES=(env reference ae train matrix figures aggregate)
# Phase 17：主資料集目錄在 matrix 之後多一個 diagnostics（DiT 的引導分支診斷，`dit_guidance.py`）；另外兩個 CIFAR-10 目錄仍是七個階段。
PRIMARY_STAGES=(env reference ae train matrix diagnostics figures aggregate)
MODELS=(ddpm_unet_pixel fm_unet_pixel ddpm_unet_latent ddpm_dit_pixel)
SEEDS=(0 1 2)
# Phase 8 的主模型（訓練腳本由 train_script_for 依名字挑；E 的似然在 baselines 階段另算）。
BASELINE_MODELS=(cvae_bern_pixel cgan_sn_pixel cgan_mlp2014_pixel)
# Phase 11 的先導：種子 0 的網路與它的訓練摘要目錄，依 plan.md Phase 11 任務 7 的順序。E 是 §6 的變體，
# 摘要在消融的訓練目錄（registry.train_summary_path）；三個預算探針最後跑，因為它們接著前一個網路訓練。
PILOT_RUNS=(
  "ddpm_unet_pixel results/train"
  "fm_unet_pixel results/train"
  "ddpm_unet_latent results/train"
  "ddpm_dit_pixel results/train"
  "cvae_bern_pixel_sigma results/phase8/ablation/train"
  "cgan_sn_pixel results/train"
  "ddpm_unet_pixel_b2 results/train"
  "ddpm_unet_pixel_b4 results/train"
  "ddpm_dit_pixel_b2 results/train"
)
# Phase 12 的研究：同樣六個配方，但三個種子、沒有預算探針（預算由標記檔的 budget_multiplier 決定）。
STUDY_RUNS=(
  "ddpm_unet_pixel results/train"
  "fm_unet_pixel results/train"
  "ddpm_unet_latent results/train"
  "ddpm_dit_pixel results/train"
  "cvae_bern_pixel_sigma results/phase8/ablation/train"
  "cgan_sn_pixel results/train"
)
# Phase 13 起的主資料集（runs/cifar10_primary/）：矩陣用到的配方與各自的訓練摘要目錄，各三個種子。Phase 13 是基準，
# Phase 14 加 Flow Matching 與 DiT，Phase 15 加潛空間、VAE（§6 的變體，摘要在消融的訓練目錄）與 GAN，Phase 17 加三個變因組合；
# Phase 18 加兩個預算探針與 patch 2 的潛空間 DiT；順序與 matrix.build_cifar10_primary_matrix 的模型一致（測試釘住）。
# 每一行是「模型 摘要目錄」。探針排在它們的 origin（ddpm_unet_latent、ddpm_dit_latent）之後，因為要接著那兩個網路的 _last.pt。
PRIMARY_RUNS=(
  "ddpm_unet_pixel results/train"
  "fm_unet_pixel results/train"
  "ddpm_dit_pixel results/train"
  "ddpm_unet_latent results/train"
  "cvae_bern_pixel_sigma results/phase8/ablation/train"
  "cgan_sn_pixel results/train"
  "fm_unet_latent results/train"
  "ddpm_dit_latent results/train"
  "fm_dit_latent results/train"
  "ddpm_unet_latent_b8 results/train"
  "ddpm_dit_latent_b8 results/train"
  "ddpm_dit_latent_p2 results/train"
)
# PRIMARY_RUNS 裡只訓練種子 0 的配方：矩陣裡它們只有種子 0 的格位（plan.md §6 的 Phase 18；測試釘住這份清單與矩陣一致）。
# 少了它，train 階段會替每個探針多訓練兩個沒有格位的網路。
PRIMARY_SEED0_ONLY=(ddpm_unet_latent_b8 ddpm_dit_latent_b8)
DATASET=mnist
DRY_RUN=0
FROM=env
ARGV="$0 $*"

usage() {
  echo "用法：bash scripts/reproduce.sh [--dry-run] [--from STAGE] [--dataset mnist|cifar10|cifar10_b2|cifar10_primary]；STAGE 在 MNIST 是 ${MNIST_STAGES[*]} 之一，cifar10_primary 是 ${PRIMARY_STAGES[*]} 之一，其餘是 ${PILOT_STAGES[*]} 之一" >&2
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --from) shift; FROM="${1:-}" ;;
    --dataset) shift; DATASET="${1:-}" ;;
    -h|--help) usage; exit 0 ;;
    *) echo "未知的參數：$1" >&2; usage; exit 2 ;;
  esac
  shift
done

# 資料集決定階段清單與工作目錄。MNIST 在倉庫根目錄；CIFAR-10 的三個執行目錄在 runs/ 底下，
# 腳本與原始碼從那裡往上兩層找。`--dataset` 的值是**執行目錄**的名字（cifar10 先導、cifar10_b2 研究、cifar10_primary 主資料集），
# 資料集本身都是 CIFAR-10，所以三者都 export GENLAB_DATASET=cifar10。
case "$DATASET" in
  mnist) STAGES=("${MNIST_STAGES[@]}"); SCRIPTS=scripts; SRC=src ;;
  cifar10|cifar10_b2|cifar10_primary)
    STAGES=("${PILOT_STAGES[@]}"); SCRIPTS=../../scripts; SRC=../../src
    if [ "$DATASET" = cifar10_primary ]; then STAGES=("${PRIMARY_STAGES[@]}"); fi
    if [ ! -f "runs/$DATASET/dataset.json" ]; then
      echo "缺少 runs/$DATASET/dataset.json（plan.md §3.2 的標記檔）" >&2
      exit 2
    fi
    cd "runs/$DATASET"
    export GENLAB_DATASET=cifar10
    ;;
  *) echo "未知的資料集：$DATASET" >&2; usage; exit 2 ;;
esac

start_index=-1
for i in "${!STAGES[@]}"; do
  if [ "${STAGES[$i]}" = "$FROM" ]; then start_index=$i; fi
done
if [ "$start_index" -lt 0 ]; then
  echo "未知的階段：$FROM" >&2
  usage
  exit 2
fi

# 印出指令；非 dry-run 才執行。任何一步非零就停在那裡（set -e），之後用 --from 接續。
run() {
  echo "+ $*"
  if [ "$DRY_RUN" -eq 0 ]; then "$@"; fi
}

# 各階段的估時：只讀 results/ 與 figures/ 裡已記錄的秒數，沒有紀錄就說沒有。
# 矩陣缺格位時真正的估時要靠 run_matrix.py --dry-run 在 GPU 上實測（§2.4 第 2 條）。
eta() {
  GENLAB_SRC="$SRC" uv run python - "$1" "$DATASET" <<'PY'
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("GENLAB_SRC", "src"))

stage = sys.argv[1]
dataset = sys.argv[2]


def load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def fmt(seconds):
    if seconds >= 3600:
        return f"{seconds / 3600:.1f} 小時"
    if seconds >= 60:
        return f"{seconds / 60:.1f} 分"
    return f"{seconds:.0f} 秒"


if stage == "env":
    print("  估時：約 10 秒")
elif stage == "reference":
    judge = (load("results/reference/judge.json") or {}).get("train_seconds")
    ceiling = sum(r.get("seconds", 0) for r in (load("results/reference/real_ceiling.json") or {}).get("runs", []))
    measured = []
    if judge:
        measured.append(f"judge {fmt(judge)}")
    if ceiling:
        measured.append(f"天花板 {fmt(ceiling)}")
    prefix = "、".join(measured) + "（實測）；" if measured else ""
    print(f"  估時：{prefix}model_report、sanity 與 floors 未計時，各約 1–2 分")
elif stage == "ae":
    seconds = (load("results/train/ae_s0.json") or {}).get("ae_train_seconds")
    print(f"  估時：{fmt(seconds)}（實測），再加一次 floors 約 1 分" if seconds else "  估時：無紀錄（計畫的量級是幾分鐘）")
elif stage == "train" and dataset == "cifar10_primary":
    from genlab import registry
    from genlab.matrix import build_matrix

    # 要訓練的網路由這個目錄的矩陣決定（Phase 13 是基準，Phase 14 加 Flow Matching 與 DiT，Phase 15 加潛空間、VAE 與 GAN），不在這裡另列一份
    # C-link（Phase 16 的 `ae_prior_latent`）沒有自己的網路：它讀 ae 階段的自編碼器，摘要路徑是 None，不算在訓練裡
    # 每個配方要哪些種子也由矩陣決定：Phase 18 的兩個預算探針只有種子 0
    from genlab.matrix import ALL_VARIANTS

    runs = [pair for pair in dict.fromkeys((cell.model, cell.train_seed) for cell in build_matrix())
            if registry.train_summary_path(pair[0], 0) is not None]
    recorded = {}
    for name, seed in runs:
        data = load(registry.train_summary_path(name, seed)) or {}
        if data.get("total_seconds"):
            recorded[(name, seed)] = data["total_seconds"]
    # 預算探針的 total_seconds 含接續之前的 epoch（§4.5），加總時只算它自己多跑的那一段
    own = dict(recorded)
    for name, seed in recorded:
        origin = getattr(ALL_VARIANTS.get(name), "resume_from", None)
        if origin is not None and (origin, seed) in recorded:
            own[(name, seed)] = recorded[(name, seed)] - recorded[(origin, seed)]
    tail = "" if len(recorded) == len(runs) else "（其餘沒有紀錄；開跑前以 dry run 的估時為準）"
    print(f"  估時：{len(recorded)}/{len(runs)} 個主資料集網路有紀錄，合計 {fmt(sum(own.values()))}{tail}")
elif stage == "train" and dataset == "cifar10_b2":
    from genlab import registry

    names = [
        "ddpm_unet_pixel",
        "fm_unet_pixel",
        "ddpm_unet_latent",
        "ddpm_dit_pixel",
        "cvae_bern_pixel_sigma",
        "cgan_sn_pixel",
    ]
    runs = [(name, seed) for name in names for seed in (0, 1, 2)]
    total, count = 0.0, 0
    for name, seed in runs:
        data = load(registry.train_summary_path(name, seed)) or {}
        if data.get("total_seconds"):
            total += data["total_seconds"]
            count += 1
    tail = "" if count == len(runs) else "（其餘沒有紀錄；開跑前以 dry run 的估時為準）"
    print(f"  估時：{count}/{len(runs)} 個研究網路有紀錄，合計 {fmt(total)}{tail}")
elif stage == "train" and dataset == "cifar10":
    from genlab import registry
    from genlab.matrix import PILOT_VARIANTS

    names = ["ddpm_unet_pixel", "fm_unet_pixel", "ddpm_unet_latent", "ddpm_dit_pixel", "cvae_bern_pixel_sigma", "cgan_sn_pixel", *PILOT_VARIANTS]
    recorded = {}
    for name in names:
        data = load(registry.train_summary_path(name, 0)) or {}
        if data.get("total_seconds"):
            recorded[name] = data["total_seconds"]
    # 預算探針的 total_seconds 含接續之前的 epoch（§4.5），加總時只算它自己多跑的那一段
    own = dict(recorded)
    for name, variant in PILOT_VARIANTS.items():
        if name in own and variant.resume_from in recorded:
            own[name] = recorded[name] - recorded[variant.resume_from]
    tail = "" if len(recorded) == len(names) else "（其餘沒有紀錄；開跑前以 dry run 的估時為準）"
    print(f"  估時：{len(recorded)}/{len(names)} 個先導網路有紀錄，合計 {fmt(sum(own.values()))}{tail}")
elif stage == "train":
    from genlab.matrix import DIFFUSION_MODELS

    total, count = 0.0, 0
    for path in sorted(glob.glob("results/train/*_s[012].json")):
        data = load(path) or {}
        if data.get("model") not in DIFFUSION_MODELS:
            continue
        seconds = data.get("total_seconds")
        if seconds:
            total += seconds
            count += 1
    expected = 3 * len(DIFFUSION_MODELS)
    tail = "" if count == expected else "（其餘依計畫每個 10–40 分）"
    print(f"  估時：{count}/{expected} 個擴散網路有紀錄，合計 {fmt(total)}{tail}")
elif stage == "baselines":
    from genlab.matrix import PHASE8_MODELS

    total, count = 0.0, 0
    for path in sorted(glob.glob("results/train/*_s[012].json")):
        data = load(path) or {}
        if data.get("model") in PHASE8_MODELS and data.get("total_seconds"):
            total += data["total_seconds"]
            count += 1
    likelihood = sum((load(p) or {}).get("seconds", 0) for p in glob.glob("results/phase8/vae_likelihood/cvae_bern_pixel_s[012].json"))
    tail = "" if count == 9 else "（其餘依計畫：VAE 約 1.5 分、GAN 約 8 分、MLP GAN 約 3 分）"
    print(f"  估時：{count}/9 個網路有紀錄，訓練合計 {fmt(total)}{tail}；E 的似然（IWAE-1000）合計 {fmt(likelihood)}" + ("" if likelihood else "（無紀錄，每個約 10 分）"))
elif stage == "matrix":
    from genlab.matrix import build_matrix

    cells = [c for c in (load(p) for p in glob.glob("results/cells/*.json")) if c]
    generation = sum(c["generation"]["generation_seconds"] for c in cells)
    print(
        f"  估時：{len(cells)}/{len(build_matrix())} 格有紀錄，生成合計 {fmt(generation)}，每格評估另約 40 秒"
        f"（{fmt(40 * len(cells))}）；已有 JSON 的格位會被跳過，缺的格位用 run_matrix.py --dry-run 實測"
    )
elif stage == "ablation":
    from genlab.matrix import build_ablation_matrix

    from genlab.matrix import VARIANTS

    train_total = sum((load(p) or {}).get("total_seconds", 0) for p in glob.glob("results/phase8/ablation/train/*_s[012].json"))
    cells = [c for c in (load(p) for p in glob.glob("results/phase8/ablation/cells/*.json")) if c]
    ids = {c.cell_id for c in build_ablation_matrix()}
    runs = {(c.model, c.train_seed) for c in build_ablation_matrix() if c.model in VARIANTS and VARIANTS[c.model].trained}
    done = sum(1 for c in cells if c.get("cell_id") in ids)
    print(
        f"  估時：變體網路的訓練已記錄 {fmt(train_total)}（消融矩陣要 {len(runs)} 個 (變體, 種子) 的 checkpoint）；"
        f"消融矩陣 {done}/{len(ids)} 格有紀錄，每格約 40 秒（{fmt(40 * (len(ids) - done))} 待跑）"
    )
elif stage == "robustness":
    from genlab.eval.feature_spaces import ROBUST_SPACES
    from genlab.matrix import build_ablation_matrix, build_matrix

    needed = len(ROBUST_SPACES) * (len(build_matrix()) + len(build_ablation_matrix()))
    done = sum(len(glob.glob(f"results/robustness/{space}/*.json")) for space in ROBUST_SPACES)
    print(
        f"  估時：重打分紀錄 {done}/{needed} 份，每份約 1–3 秒（{fmt(2 * (needed - done))} 待跑）；"
        "另有 ae_s1 約 3 分、兩個 judge 各約 1 分、參考列約 1 分"
    )
elif stage == "train_cost":
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_cost", "scripts/train_cost.py")
    train_cost = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_cost)
    from genlab.registry import trained_recipes

    names = list(trained_recipes())
    estimate = train_cost.estimate_seconds(names)
    flops = len(names) - len(estimate["missing_flops"])
    timing = len(names) - len(estimate["missing_timing"])
    seconds = estimate["flops_seconds"] + estimate["timing_seconds"]
    tail = f"約 {fmt(seconds)}（依記錄的每 epoch 秒數，含前後錨點；量測前關掉會用 GPU 的程式）" if seconds else "紀錄都在，不會跑任何東西"
    print(f"  估時：FLOPs 紀錄 {flops}/{len(names)} 份、量測紀錄 {timing}/{len(names)} 份；{tail}")
elif stage == "diagnostics":
    from genlab.eval import guidance_branches as gb

    records = [load(p) for p in glob.glob("results/phase17/dit_guidance/swaps/*.json")]
    generation = sum(r["generation"]["generation_seconds"] for r in records if r)
    branches = len(glob.glob("results/phase17/dit_guidance/branches/*.json"))
    print(
        f"  估時：{len(records)}/{len(gb.swap_sets())} 組交換有紀錄，生成合計 {fmt(generation)}；分支紀錄 {branches}/13 份（每份不到一分鐘）。"
        "跨骨幹的集合只在對照通過有效性規則的 w 上跑；缺的用 dit_guidance.py --dry-run 實測"
    )
    # Phase 18：移植與時間窗的集合、既有集合的補記與類別掃描
    from genlab.config import cifar10_primary_profile
    from genlab.eval import guidance_vector as gv

    w_main = cifar10_primary_profile().evaluation.w_main
    planned = len(gv.transplant_sets(w_main)) + len(gv.window_sets(w_main))
    sets = [load(p) for p in glob.glob("results/phase18/guidance_vector/sets/*.json")]
    generation = sum(r["generation"]["generation_seconds"] for r in sets if r)
    others = len(glob.glob("results/phase18/guidance_vector/distances/*.json")) + len(glob.glob("results/phase18/guidance_vector/sweeps/*.json"))
    print(
        f"  Phase 18：{len(sets)}/{planned} 組移植與時間窗有紀錄，生成合計 {fmt(generation)}；補記與類別掃描 {others}/9 份。"
        "跨骨幹的移植只在對照通過有效性規則時跑"
    )
elif stage == "figures":
    log = load("figures/figures_log.json") or {}
    seconds = sum(r.get("seconds", 0) for records in log.get("figures", {}).values() for r in records)
    print(f"  估時：{fmt(seconds)}（實測）" if seconds else "  估時：約 1 分")
elif stage == "aggregate":
    print("  估時：約 10 秒")
PY
}

stage_env() {
  run uv run python "$SCRIPTS/env_check.py"
}

stage_reference() {
  run uv run python "$SCRIPTS/reference.py" --judge
  run uv run python "$SCRIPTS/model_report.py" --model ddpm_unet_pixel
  run uv run python "$SCRIPTS/model_report.py" --model ddpm_dit_pixel --match-unet
  run uv run python "$SCRIPTS/reference.py" --ceiling
  run uv run python "$SCRIPTS/reference.py" --sanity
  run uv run python "$SCRIPTS/reference.py" --floors
  # Phase 8：E 家族的兩個參考數字（二值化的域偏移地板與 TSTR 天花板）；CIFAR-10 的 E 是高斯似然，不做二值化（§4.4）
  if [ "$DATASET" = mnist ]; then run uv run python "$SCRIPTS/reference.py" --binarise; fi
  # Phase 8：GAN 探針的 null 分布（探針的地板與抽樣雜訊的上界；G-F(iii) 的門檻是固定的，不由它定。CPU 幾十秒；train_gan.py 讀它）
  run uv run python "$SCRIPTS/reference.py" --probe-null
  # Phase 8：模糊的真實影像在 judge 空間的 PRDC（讀 VAE 的 density 用；CPU／GPU 幾秒）
  run uv run python "$SCRIPTS/reference.py" --blur
}

# 依模型名挑訓練腳本：VAE 走 train_vae.py，GAN 走 train_gan.py（登錄表的家族）。
train_script_for() {
  case "$1" in
    cvae_*) echo "$SCRIPTS/train_vae.py" ;;
    cgan_*) echo "$SCRIPTS/train_gan.py" ;;
    *) echo "$SCRIPTS/train.py" ;;
  esac
}

# 訓練一個網路（主模型或變體），沿用 train 階段的跳過／續訓語意；第三個引數是它的訓練摘要所在的目錄（只用來判斷摘要在不在）。
train_one() {
  local model="$1" seed="$2" summary_dir="$3"
  local script
  script="$(train_script_for "$model")"
  if [ -f "checkpoints/${model}_s${seed}.pt" ] && [ -f "${summary_dir}/${model}_s${seed}.json" ]; then
    echo "  跳過 ${model} s${seed}：checkpoint 與訓練摘要都在"
  elif [ -f "checkpoints/${model}_s${seed}_last.pt" ]; then
    run uv run python "$script" --model "$model" --train-seed "$seed" --resume
  else
    run uv run python "$script" --model "$model" --train-seed "$seed"
  fi
}

# 這個配方是不是只訓練種子 0（PRIMARY_SEED0_ONLY）。
seed0_only() {
  local name
  for name in "${PRIMARY_SEED0_ONLY[@]}"; do
    if [ "$name" = "$1" ]; then return 0; fi
  done
  return 1
}

# E 的似然 JSON 永不覆寫：存在就跳過。k 不是協定值時檔名帶 _k{k}。
likelihood_one() {
  local model="$1" seed="$2" k="${3:-}"
  local suffix=""
  if [ -n "$k" ]; then suffix="_k${k}"; fi
  if [ -f "results/phase8/vae_likelihood/${model}_s${seed}${suffix}.json" ]; then
    echo "  跳過 ${model} s${seed} 的似然：JSON 已在"
  elif [ -n "$k" ]; then
    run uv run python "$SCRIPTS/train_vae.py" --model "$model" --train-seed "$seed" --likelihood --iwae-k "$k"
  else
    run uv run python "$SCRIPTS/train_vae.py" --model "$model" --train-seed "$seed" --likelihood
  fi
}

stage_ae() {
  run uv run python "$SCRIPTS/train_ae.py" --train-seed 0
  # eps_latent 的地板要有 ae_s0.pt 才算得出來（§4.8），所以自編碼器之後再跑一次 --floors。
  run uv run python "$SCRIPTS/reference.py" --floors
}

stage_train() {
  if [ "$DATASET" = cifar10 ]; then
    local entry
    for entry in "${PILOT_RUNS[@]}"; do
      train_one "${entry% *}" 0 "${entry#* }"
    done
    return
  fi
  if [ "$DATASET" = cifar10_primary ]; then
    # Phase 13 的基準、Phase 14 的軸向 B、D、Phase 15 的軸向 C、E、F、Phase 17 的三個組合與 Phase 18 的 patch 2，各三個種子；
    # Phase 18 的兩個預算探針只有種子 0（plan.md §6 的主資料集矩陣）。
    local entry seed
    for entry in "${PRIMARY_RUNS[@]}"; do
      for seed in "${SEEDS[@]}"; do
        if [ "$seed" != 0 ] && seed0_only "${entry% *}"; then continue; fi
        train_one "${entry% *}" "$seed" "${entry#* }"
      done
    done
    return
  fi
  if [ "$DATASET" = cifar10_b2 ]; then
    local entry seed
    for entry in "${STUDY_RUNS[@]}"; do
      for seed in "${SEEDS[@]}"; do
        train_one "${entry% *}" "$seed" "${entry#* }"
      done
    done
    return
  fi
  for model in "${MODELS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      if [ -f "checkpoints/${model}_s${seed}.pt" ] && [ -f "results/train/${model}_s${seed}.json" ]; then
        echo "  跳過 ${model} s${seed}：checkpoint 與訓練摘要都在"
      elif [ -f "checkpoints/${model}_s${seed}_last.pt" ]; then
        run uv run python "$SCRIPTS/train.py" --model "$model" --train-seed "$seed" --resume
      else
        run uv run python "$SCRIPTS/train.py" --model "$model" --train-seed "$seed"
      fi
    done
  done
}

stage_baselines() {
  for model in "${BASELINE_MODELS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      train_one "$model" "$seed" results/train
    done
  done
  for seed in "${SEEDS[@]}"; do
    likelihood_one cvae_bern_pixel "$seed"
  done
}

stage_matrix() {
  # Phase 18：三個新取樣器的格位開跑之前先做實作的檢核（plan.md §4.9）；紀錄已經在就不重做，不過就停在這裡。
  if [ "$DATASET" = cifar10_primary ] && [ ! -f results/phase18/sampler_check.json ]; then
    run uv run python "$SCRIPTS/sampler_check.py"
  fi
  run uv run python "$SCRIPTS/run_matrix.py" --run
}

stage_diagnostics() {
  # Phase 17：分支的內積紀錄、對照集合，再來是對照通過的 w 上的跨骨幹集合；有紀錄的單位一律跳過。
  # Phase 18 的單位接在後面：既有集合的補記、類別掃描、移植（對照通過才跑跨骨幹的）、時間窗。
  # 先做檢核：引導向量的包裝退化成純模型時，一批影像要重現矩陣階段存下的格位；不過就不該往下跑。
  run uv run python "$SCRIPTS/dit_guidance.py" --check
  run uv run python "$SCRIPTS/dit_guidance.py" --run
}

stage_ablation() {
  # 變體清單來自 matrix.VARIANTS，種子來自消融矩陣（§6）：名字、是不是 E-lik（每個種子都算 k = 100 的似然）、要訓練的種子。
  local lines
  lines="$(uv run python - <<'PY'
import sys
sys.path.insert(0, "src")
from genlab.matrix import E_LIK_VARIANTS, VARIANTS, build_ablation_matrix
seeds = {}
for cell in build_ablation_matrix():
    seeds.setdefault(cell.model, set()).add(cell.train_seed)
for name, variant in VARIANTS.items():
    if not variant.trained:
        continue
    print(name, "1" if name in E_LIK_VARIANTS else "0", " ".join(str(s) for s in sorted(seeds[name])))
PY
)"
  # Windows 的 Python 對管線寫出 CRLF；不去掉 \r，每行最後一個種子會變成「2\r」，
  # checkpoint 與 JSON 的存在檢查全部落空，已完成的網路會被重訓、覆寫。
  lines="${lines//$'\r'/}"
  while read -r name is_lik seeds; do
    [ -z "$name" ] && continue
    for seed in $seeds; do
      train_one "$name" "$seed" results/phase8/ablation/train
      if [ "$is_lik" = "1" ]; then likelihood_one "$name" "$seed" 100; fi
    done
  done <<< "$lines"
  run uv run python "$SCRIPTS/run_matrix.py" --ablation --run
}

stage_robustness() {
  # ae_s1 是特徵空間，不是任何生成器的第一階段：它的重建閘門只記錄、不擋（§4.7 第 6 項）。
  if [ -f "checkpoints/ae_s1.pt" ] && [ -f "results/train/ae_s1.json" ]; then
    echo "  跳過 ae_s1：checkpoint 與訓練摘要都在"
  else
    run uv run python "$SCRIPTS/train_ae.py" --train-seed 1 || echo "  ae_s1 的重建閘門未通過：穩健性空間只記錄這件事"
  fi
  run uv run python "$SCRIPTS/reference.py" --robust-spaces
  run uv run python "$SCRIPTS/rescore.py" --run --all-spaces
  run uv run python "$SCRIPTS/rescore.py" --run --all-spaces --ablation
  run uv run python "$SCRIPTS/rescore.py" --check
  run uv run python "$SCRIPTS/rescore.py" --check --ablation
}

stage_train_cost() {
  # 量測前關掉會用 GPU 的程式。錨點沒過（或某個配方失敗）時不寫量測紀錄、以非零結束，其餘階段照常，
  # 之後在安靜的機器上用 --from train_cost 重跑；FLOPs 紀錄與負載無關，照寫。
  run uv run python "$SCRIPTS/train_cost.py" --run || echo "  訓練成本的量測沒有完成：量測紀錄沒有寫入，其餘階段照常"
}

stage_figures() {
  run uv run python "$SCRIPTS/figures.py"
}

stage_aggregate() {
  run uv run python "$SCRIPTS/aggregate.py"
}

echo "=== 設定 ==="
echo "argv    : $ARGV"
echo "dry-run : $DRY_RUN"
echo "dataset : $DATASET（工作目錄 $(pwd)）"
echo "from    : $FROM"

for i in "${!STAGES[@]}"; do
  if [ "$i" -lt "$start_index" ]; then continue; fi
  stage="${STAGES[$i]}"
  echo
  echo "=== 階段 $((i + 1))/${#STAGES[@]}：${stage} ==="
  if [ "$DRY_RUN" -eq 1 ]; then eta "$stage"; fi
  "stage_${stage}"
done

echo
if [ "$DRY_RUN" -eq 1 ]; then
  echo "以上只是列出；拿掉 --dry-run 才會執行。"
else
  echo "=== 完成 ==="
fi
