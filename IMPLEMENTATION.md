# genlab 程式細節與訓練流程

本文件走讀倉庫裡的每一個模組與腳本，說明四個擴散網路是怎麼被程式訓練出來、
怎麼取樣、怎麼被評估成 108 格的結果（v1.0）；Phase 8 的 VAE 與 GAN、Phase 9 的穩健性與收尾整理、Phase 10 的訓練成本見第 16 節，
Phase 11 的 CIFAR-10 先導、Phase 12 的三種子研究、Phase 13 起的主資料集、Phase 14 的軸向 B、D、Phase 15 的軸向 C、E、F 與 Phase 16 的網格見第 17 到 22 節，Phase 17 的積分器、變因組合與引導分支的診斷見第 23 節。它與其他三份文件的分工：

| 文件 | 角色 |
|---|---|
| `plan.md` | 規範：協定常數、實驗矩陣、phase 與驗收條件。本文件引用它的章節（§x.y）時指的都是 plan.md。 |
| `README.md` | 使用說明：指令、主表、復現指南。 |
| `CHANGELOG.md` | 唯一的紀錄：每個數字怎麼來、當時怎麼解讀、計畫沉默處的決定。 |
| 本文件 | 程式怎麼寫：每個檔案做什麼、關鍵公式在哪一行、訓練迴圈的每一步順序。 |

本文件只描述程式行為與協定常數，不引用任何量測結果；量測值一律指向 `results/` 下的
JSON 或 CHANGELOG 的條目。凡程式與 plan.md 或 docstring 有出入，以程式為準，並在
第 14 節集中列出。散文為繁體中文，識別字、旗標與 JSON 鍵保留英文（§2.2 第 2 條）。

建議閱讀順序：先看第 1 節的全景與資料流，再依「設定 → 資料 → 種子 → 網路 → 擴散數學 →
訓練 → 生成 → 評估」的順序讀；第 10 到 13 節是參考值、編排、圖表與測試，第 15 節是速查附錄。

---

## 1. 全景

### 1.1 目錄與模組職責

```
src/genlab/
  config.py            協定常數主要的定義點；Profile、smoke profile、執行目錄的標記與 CIFAR-10 的 profile
  data.py              MNIST 與 CIFAR-10 載入、[-1, 1] 與 uint8 互換、類別平衡子集、批次迭代
  utils.py             執行環境、derive_seed、metadata 區塊、JSON 讀寫、ClipStats、計時
  matrix.py            MNIST 的主矩陣（v1.0 的 108 格，Phase 9 後 153 格）與消融矩陣、CIFAR-10 三個目錄的矩陣、cell id 文法、全部推導種子
  registry.py          模型登錄表：每個模型怎麼建、載入、取樣與顯示（Phase 8，第 16.1 節）
  training.py          擴散網路與 VAE 共用的訓練迴圈（AdamW、EMA、checkpoint、續跑、快照鉤子）
  training_gan.py      GAN 的訓練迴圈：兩個最佳化器、n_dis、生成器 EMA、FD 探針（Phase 8，第 16.3 節）
  generate.py          一個格位的生成集合：批次取樣、clamp 與 uint8 量化、sidecar JSON
  nn/
    embeddings.py      正弦時間步嵌入、類別嵌入（含 null token）、2-D sin-cos 位置嵌入
    blocks.py          U-Net 元件：GroupNorm、條件殘差區塊、顯式注意力、上下採樣
    unet.py            基準 U-Net（基準、軸向 A、B、C 共用）
    dit.py             DiT：patchify、adaLN-Zero、顯式注意力、unpatchify（軸向 D）
    autoencoder.py     KL 正規化自編碼器（軸向 C 第一階段）
    classifier.py      分類器 CNN：judge、TSTR 分類器、FD/PRDC 的特徵空間
    vae.py             類別條件的卷積 VAE（設定 E，第 16.2 節）
    gan.py             條件 GAN 與 2014 年的 MLP GAN（設定 F、F0，第 16.3 節）
  diffusion/
    schedule.py        線性 β 排程與所有預算量、q_sample、後驗係數
    cfg.py             classifier-free guidance：guided_prediction 與 drop_labels
    ddpm.py            ε 預測損失、祖先取樣
    ddim.py            DDIM 子序列、係數、確定性取樣（軸向 A）
    flow.py            Flow Matching 損失、Euler 取樣（軸向 B）
    latent.py          LatentWrapper、latent_loss_fn（軸向 C）
  baselines/           Phase 8（第 16.2 到 16.4 節）
    samplers.py        一次前向的取樣器：direct、prior、gauss、gmm
    density.py         逐類高斯與對角 GMM 的 EM
    vae.py             似然（Bernoulli、continuous Bernoulli、高斯）、ELBO、IWAE
    gan.py             GAN 的損失、正則與閘門 G-F(iii) 的統計量
  eval/
    classifier_metrics.py  train_classifier、tstr、trts、load_judge
    feature_metrics.py     feature_stats、frechet_distance、knn_radius、prdc、prdc_per_class
    memorization.py        nearest_neighbour、calibrate、memorization_report
    efficiency.py          parameter_count、FLOPs、efficiency_report
    report.py              CELL_KEYS、evaluate_generated_set、build_cell_report
    feature_spaces.py      穩健性的特徵空間（Phase 9，第 16.7 節）
scripts/
  env_check.py         新機器第一個跑的：CUDA、sm_120、核心啟動
  model_report.py      參數量與 FLOPs；DiT 的參數配平
  reference.py         judge、真實天花板、metric sanity、損失地板；Phase 8、9 的參考值見第 16.6 節
  train.py             訓練一個擴散網路（四個模型；CIFAR-10 的先導目錄另有四個預算探針）
  train_ae.py          訓練自編碼器、量 scale_factor、重建閘門
  train_vae.py         訓練設定 E 與它的變體、算似然（第 16.2 節）
  train_gan.py         訓練設定 F、F0 與它們的變體（第 16.3 節）
  sample.py            從 checkpoint 取樣成 10×8 網格
  evaluate.py          一個 cell id → 生成（若缺）→ 評估 → cell JSON
  run_matrix.py        兩個矩陣的執行器：--list / --dry-run / --run / --missing [--ablation]
  rescore.py           在穩健性的特徵空間裡重打分已存的生成集合（第 16.7 節）
  train_cost.py        訓練 FLOPs 與受控短跑（第 16.11 節）
  figures.py           V 系列圖（讀 checkpoint 與生成集）
  aggregate.py         表格、F 系列圖、index.html（只讀 results/）
  reproduce.sh         十一個階段的固定順序（v1.0 七個，Phase 8 加兩個、Phase 9 與 Phase 10 各加一個）；--dataset 的 CIFAR-10 目錄是七個階段
tests/                 55 個測試檔，CPU、合成資料
results/               cells/ train/ reference/ tables/ phase8/ robustness/ train_cost/（JSON 與表格入版控）
figures/               PNG、figures_log.json、index.html（入版控）
runs/                  CIFAR-10 的三個執行目錄 cifar10/、cifar10_b2/、cifar10_primary/，各有自己的 results/ 與 figures/（第 17 到 22 節）
checkpoints/ data/ samples/ generated/   忽略
```

### 1.2 資料流

```
MNIST (torchvision) --data.load_split--> Split[-1,1] float32 (N,1,28,28)
        |
        |  scripts/reference.py --judge                 -> checkpoints/judge.pt, results/reference/judge.json
        |  scripts/train_ae.py                          -> checkpoints/ae_s0.pt (含 scale_factor), results/train/ae_s0.json
        |  scripts/train.py --model M --train-seed s    -> checkpoints/M_s{s}.pt (含 ema), results/train/M_s{s}.json, samples/M_s{s}/epoch_e.png
        v
scripts/evaluate.py --cell {cell_id}
   parse_cell_id -> Cell(model, sampler, steps, w, train_seed)
   load_ema_model(checkpoint)      [軸向 C 另載入 ae_s0 成 LatentWrapper]
   generate.generate_set(sampler)  -> generated/{cell_id}.pt (uint8) + .json (sidecar, git_commit)
   eval.report.evaluate_generated_set -> results/cells/{cell_id}.json   [永不覆寫]
        |
        |  scripts/run_matrix.py --run   對矩陣的每一格以子行程呼叫 evaluate.py，已有 JSON 者跳過
        v
scripts/aggregate.py   只讀 results/  -> results/tables/*, figures/F*.png, figures/index.html, README 標記區塊
scripts/figures.py     讀 checkpoint 與 generated/ -> figures/V*.png, figures/figures_log.json
```

兩條不變量貫穿全部程式（§4.10 規則 1）：表格與 F 圖裡的每個數字只來自 `results/`；
V 圖裡的每張影像只來自儲存的生成集合，或 checkpoint 加上記錄在 `figures_log.json` 的種子。

### 1.3 相依與「從零寫」的邊界

`pyproject.toml` 只允許 `torch`、`torchvision`、`numpy`、`tqdm`、`matplotlib` 與開發用的
`pytest`（§2.1）。程式碼實際用到 torchvision 的只有兩處：`data.load_split` 的
`torchvision.datasets.MNIST`，以及 `utils.save_image_grid` 的 `make_grid` / `save_image`。

以下全部在本倉庫內實作，不從函式庫匯入：正弦時間步嵌入、殘差區塊、注意力（顯式 q/k/v
矩陣乘法與 softmax，不用 `nn.MultiheadAttention`、`nn.TransformerEncoderLayer` 或
`F.scaled_dot_product_attention`）、U-Net、DiT、自編碼器、分類器、雜訊排程、三個取樣器、
guidance、Flow Matching 損失、EMA、Fréchet 距離（`torch.linalg.eigh`，不用 scipy）、PRDC、
TSTR/TRTS、記憶化檢查。允許直接用的基本層：`nn.Conv2d`、`nn.Linear`、`nn.GroupNorm`、
`nn.LayerNorm`、`nn.Embedding`、激活函數、分類器內的 `nn.BatchNorm2d`，以及
`torch.utils.flop_counter.FlopCounterMode`。沒有任何預訓練權重。

### 1.4 執行環境

每支腳本開頭呼叫 `utils.setup_runtime()`（`env_check.py` 例外，它分開呼叫下面兩個函式），它做兩件事：

- `force_utf8_console()`：把 `sys.stdout` 與 `sys.stderr` 重設為 UTF-8 並開啟
  `line_buffering`。前者解決 Windows cp950 下中文變亂碼，後者解決輸出被導向檔案時
  整塊緩衝、跑一小時卻看不到任何進度。
- `setup_numerics()`：開啟 TF32。若 `torch.backends.cuda.matmul` 有 `fp32_precision`
  屬性（PyTorch 2.9 起），設 `matmul.fp32_precision = "tf32"` 與
  `cudnn.conv.fp32_precision = "tf32"`；否則回退到 `allow_tf32 = True`。兩組旗標絕不同時設。
  回傳實際用到的 API 名稱。

`scripts/env_check.py` 是新機器上第一個要跑的腳本，它只匯入 `genlab.utils` 的 `force_utf8_console` 與 `setup_numerics`。它印出 Python、
torch、CUDA、cuDNN、torchvision 版本，查 `torch.cuda.get_device_capability()` 並由它組出
`sm_{major}{minor}`（RTX 5070 是 `sm_120`），檢查該字串在 `torch.cuda.get_arch_list()` 裡，
然後真的跑一次 512×512 矩陣乘法與一次 `Conv2d(1, 64, 3)` 對 (8, 1, 28, 28) 的卷積。理由：
wheel 缺該架構時 `import torch` 與 `is_available()` 都會成功，失敗只在第一次核心啟動時出現。
CUDA 不可用或架構不在清單裡就非零退出。它接受 `--smoke` 但無作用，不寫任何 JSON。

---

## 2. 設定與常數（`src/genlab/config.py`）

plan.md §4 的數字原則上只在這個檔案出現一次，其他模組讀它（少數常數住在用到它的模組：穩健性空間的定義與容差在
`eval/feature_spaces.py`、訓練成本量測的常數在 `scripts/train_cost.py`、閘門 G-E(ii) 的門檻在 `scripts/train_vae.py`）；`utils.metadata_block()`
再把整份 `Profile` 寫進每個結果 JSON 的 `metadata.config`，所以任何數字都能回推到產生它的
參數。所有 dataclass 都是 `frozen=True`；`dataclasses.replace` 由這裡再匯出，腳本用它
改單一欄位（例如潛空間 U-Net 的進出通道）。

### 2.1 各 dataclass 與預設值

`ScheduleConfig`（§4.3）

| 欄位 | 預設 |
|---|---|
| `num_timesteps` | 1000 |
| `beta_start` | 1e-4 |
| `beta_end` | 0.02 |
| `MAX_BETA` | 0.999（夾上端用） |

類別方法 `for_timesteps(T)`：`scale = 1000 / T`，回傳
`beta_start = min(1e-4 · scale, MAX_BETA)`、`beta_end = min(0.02 · scale, MAX_BETA)`。
目的是保住 Σβ（也就是 ᾱ_T 的量級）：T = 50 而端點不縮放時 √ᾱ_T ≈ 0.78，x_T 還留著大部分
訊號，排程索引寫反也測不出來。

`UNetConfig`（§4.4）

| 欄位 | 預設 |
|---|---|
| `in_channels` / `out_channels` | 1 / 1 |
| `base_channels` | 64 |
| `channel_mults` | (1, 2, 4) |
| `num_res_blocks` | 2 |
| `num_groups` | 8 |
| `attention_levels` | (1,) |
| `attention_in_bottleneck` | True |
| `num_heads` | 4 |
| `time_embed_dim` | 256 |
| `num_classes` | 10（嵌入表 11 項，索引 10 是 null token） |

`DiTConfig`（§4.4）

| 欄位 | 預設 |
|---|---|
| `image_size` | 28 |
| `in_channels` | 1 |
| `patch_size` | 2 |
| `hidden_size` | 256 |
| `num_heads` | 4 |
| `depth` | 10 |
| `mlp_ratio` | 4.0 |
| `time_embed_dim` | 256 |
| `num_classes` | 10 |

`depth = 10` 不是設計值，是 `scripts/model_report.py --match-unet` 在 d、heads、p 固定下
掃 N 得到的（見第 10.5 節），候選與選中的理由記在 `results/reference/dit_matching.json`。

`AEConfig`（§4.4）

| 欄位 | 預設 |
|---|---|
| `in_channels` | 1 |
| `channels` | (32, 64, 128) |
| `z_channels` | 4 |
| `beta_kl` | 1e-4 |
| `num_groups` | 8 |

`ClassifierConfig`（§4.4）

| 欄位 | 預設 |
|---|---|
| `channels` | (32, 64, 128) |
| `pool_after` | (True, True, False) |
| `adaptive_size` | 4 |
| `feature_dim` | 256 |
| `dropout` | 0.5 |
| `num_classes` | 10 |

`TrainConfig`（§4.5，protocol constant，四個擴散網路完全相同）

| 欄位 | 預設 |
|---|---|
| `batch_size` | 128 |
| `epochs` | 40 |
| `lr` | 2e-4 |
| `betas` | (0.9, 0.999) |
| `weight_decay` | 0.0 |
| `grad_clip` | 1.0 |
| `ema_decay` | 0.999 |
| `p_uncond` | 0.1 |
| `drop_last` | True |
| `train_images` | None（用完整 60,000 張） |

`AETrainConfig`：`batch_size = 128`、`epochs = 30`、`lr = 1e-3`，無 EMA。

`JudgeConfig`：`batch_size = 64`、`epochs = 20`、`lr = 1e-3`、`cosine_decay = True`、
`seed = 12345`、`min_test_accuracy = 0.99`、`enforce_min_accuracy = True`。

`EvalConfig`（§4.6、§4.7）

| 欄位 | 預設 |
|---|---|
| `images_per_class` | 1000 |
| `generation_batch` | 250 |
| `tstr_epochs` / `tstr_lr` / `tstr_batch_size` / `tstr_cosine_decay` | 20 / 1e-3 / 64 / True |
| `prdc_k` | 5 |
| `fd_ridge` | 1e-6 |
| `mem_percentile` | 1.0 |
| `mem_calibration_split` | 0.5 |
| `mem_hist_bins` / `mem_hist_max` | 64 / 8.0 |
| `w_grid` | (1.0, 1.5, 2.0, 3.0, 5.0, 8.0) |
| `w_main` | 2.0 |
| `step_grid` | (10, 20, 50, 100) |
| `ancestral_steps` | 1000 |

`generation_batch` 是 250。plan.md 的第一版寫 1000，Phase 9 把 §3.1 與 §4.6 改成 250；docstring 記的理由：注意力分數矩陣是顯式張量
（(B·heads, 196, 196)，有 guidance 時等效批次翻倍），而且在這台 GPU 上實測 batch 250
每張影像反而比 1000 快。實際批次記在每格的 `generation.generation_batch`。

`FigureConfig`：`vis_steps = 50`、`vis_w = 2.0`、`snapshot_epochs = (1, 2, 5, 10, 20, 40)`。
這些不是評估協定的一部分，改了不會動任何指標。

`Profile` 把上面全部綁在一起：`name`、`smoke`、`schedule`、`unet`、`dit`、`ae`、
`classifier`、`train`、`ae_train`、`judge`、`evaluation`、`figures`；Phase 8 加了 `vae`、`vae_train`、`gan`、`gan2014`、
`likelihood`、`gmm`，Phase 11 加了 `data` 與 `pilot`，共 20 個欄位。

### 2.2 smoke profile

`get_profile(smoke)` 是每支腳本 `--smoke` 旗標的唯一入口。`smoke_profile()` 覆寫：

| 項目 | 正式 | smoke | 理由 |
|---|---|---|---|
| 排程 | T = 1000 | `ScheduleConfig.for_timesteps(50)`，端點 2e-3 / 0.4 | 保住 √ᾱ_T ≈ 3e-3，索引錯誤仍會被抓 |
| U-Net | base 64 | base 16 | 縮小 |
| DiT | d 256, N 10 | d 32, N 2 | 縮小 |
| AE | (32, 64, 128) | (8, 16, 32) | 縮小 |
| 訓練 | 40 epoch, EMA 0.999 | 1 epoch, EMA 0.9, `train_images = 512` | 512 張只有 4 步，0.999⁴ 會讓 EMA 權重 99.6% 還是初始化值 |
| AE 訓練 | 30 epoch | 2 epoch | |
| judge | 20 epoch, 門檻 99% | 2 epoch, `enforce_min_accuracy = False` | 兩個 epoch 打不到 99% |
| 評估 | 1000/類, batch 250, TSTR 20 epoch, step_grid 4 點, ancestral 1000 | 10/類, batch 50, TSTR 2 epoch, `step_grid = (10,)`, `ancestral_steps = 50` | `ancestral_steps` 必須等於 T，否則 `evaluate.build_sampler` 會擋下祖先取樣的格位 |
| 圖 | vis 50 步, 六個快照 epoch | vis 5 步, `snapshot_epochs = (1,)` | 只跑一個 epoch |

沒改的：batch 128、lr 2e-4、p_uncond 0.1、grad_clip 1.0、w_grid、AE 的 lr 與 batch、分類器設定。
全部跑在測試的合成 fixture 上（第 13 節），不下載資料。

---

## 3. 資料（`src/genlab/data.py`）

三件事在這裡定案：

1. **數值範圍**：影像一律是 float32 的 (N, 1, 28, 28)，落在 [-1, 1]。前向過程
   `x_t = √ᾱ_t·x_0 + √(1−ᾱ_t)·ε` 假設 x_0 的尺度與標準常態相當；[0, 1] 會讓訊號有非零均值。
2. **uint8 是唯一的儲存格式**，真實資料與生成資料走同一條轉換路徑，量化差異才不會混進指標。
3. **不用 `DataLoader`**：整個 split 常駐裝置記憶體，批次由一個 `torch.Generator` 的
   permutation 切出。Windows 上 worker 是 spawn，`num_workers > 0` 每個 epoch 都要重啟行程。

### 3.1 `Split`

frozen dataclass，欄位 `images`、`labels`。`__post_init__` 檢查形狀 (N, 1, 28, 28)、
標籤數相符、標籤 dtype 為 int64。方法 `__len__`、`to(device)`、`class_counts()`
（`bincount(minlength=10)`）。

### 3.2 uint8 往返

```python
def from_uint8(images):  # uint8 -> float32 [-1, 1]
    return images.to(torch.float32).div_(255.0).mul_(2.0).sub_(1.0)

def to_uint8(images):    # float [-1, 1] -> uint8；clamp 只在這裡
    scaled = images.detach().to(torch.float32).add(1.0).mul(127.5)
    return scaled.round_().clamp_(0.0, 255.0).to(torch.uint8)
```

`to_uint8` 是整個專案唯一 clamp 的地方（§4.6）。取樣器不 clamp，因為潛空間取樣器的輸出是潛碼。

### 3.3 `load_split(split, *, root="data", download=True, device=None)`

直接建 `torchvision.datasets.MNIST`；不自己實作鏡像回退，因為現行 torchvision 的
`MNIST.mirrors` 已把 ossci 鏡像排第一並用內建 md5 驗證。下載失敗時包成 `RuntimeError`，
訊息列出鏡像清單並說明手動放檔到 `data/MNIST/raw/` 後以 `download=False` 重跑。取
`dataset.data`（(N, 28, 28) uint8）與 `dataset.targets`，不逐項走 PIL；斷言筆數等於
`EXPECTED_SIZES`（train 60,000、test 10,000）；`from_uint8(raw.unsqueeze(1))` 後包成 `Split`。

### 3.4 `per_class_subset(split, n_per_class, seed)`

CPU `torch.Generator().manual_seed(seed)`；對每個類別取 `nonzero` 的索引池，
`randperm` 後取前 `n_per_class`；十類串接後再用同一個 generator 打散一次（否則標籤是排序好的
區塊，沒有 shuffle 的下游批次會看到病態排列）。真實天花板、smoke 子集、閘門的子集都靠它。

### 3.5 `iter_batches(split, batch_size, *, generator, shuffle=True, drop_last=True)`

```python
order = torch.randperm(n, generator=generator, device=generator.device)  # shuffle=False 則 arange
order = order.to(split.images.device)
limit = (n // batch_size) * batch_size if drop_last else n
for start in range(0, limit, batch_size):
    index = order[start : start + batch_size]
    yield split.images[index], split.labels[index]
```

呼叫端把同一個 generator 跨 epoch 持續使用，整個訓練的資料順序由那一個種子決定。
`drop_last=True` 讓每個 epoch 恰好 ⌊N / batch⌋ 步，訓練預算是精確的
40 × ⌊60000 / 128⌋ = 40 × 468 = 18,720 步。`steps_per_epoch(n, batch_size, drop_last)`
回傳 `n // batch_size` 或向上取整。

---

## 4. 隨機性與種子

### 4.1 `derive_seed` 與 `seed_everything`（`utils.py`）

```python
def derive_seed(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
```

取 sha256 前 8 個十六進位字元（< 2³²），`numpy.random.seed` 的上限剛好是 2³²−1。
每個種子都來自一個具名字串，看到 `gen|ddpm_unet_pixel|s0` 就知道它是什麼。

`seed_everything(seed)` 播種 `random`、`numpy.random`、`torch.manual_seed`、
`torch.cuda.manual_seed_all`。**不**強制 cuDNN deterministic：§2.3 只要求種子來源可追溯，
結論建立在三個訓練種子的 mean ± std 上。

### 4.2 訓練種子與推導種子總表

訓練種子是整數 0、1、2（`matrix.TRAIN_SEEDS`）。其餘全部由 `derive_seed` 推導：

| 用途 | 鍵字串 | 定義處 |
|---|---|---|
| 模型初始化 | 直接 `seed_everything(train_seed)` | `training.train` |
| 訓練資料順序 | `data\|{run_name}\|s{train_seed}` | `training.data_generator_seed` |
| 訓練的雜訊、時間步、標籤丟棄、AE 後驗取樣 | `noise\|{run_name}\|s{train_seed}` | `training.noise_generator_seed` |
| 訓練途中快照的固定噪音（V9） | `figure\|V9` | `scripts/train.py` |
| 生成集合的初始雜訊 | `gen\|{model}\|s{train_seed}` | `matrix.gen_seed` |
| TSTR 分類器 | `tstr\|{cell_id}` | `matrix.tstr_seed` |
| 真實天花板第 i 次的子集 | `real_ceiling\|subset\|{i}` | `matrix.real_ceiling_subset_seed` |
| 真實天花板第 i 次的 TSTR | `real_ceiling\|tstr\|{i}` | `matrix.real_ceiling_tstr_seed` |
| 估 scale_factor 那一遍 | `ae_scale\|s{train_seed}` | `matrix.ae_scale_seed` |
| 記憶化的半分切分 | `memorization\|split` | `matrix.memorization_split_seed` |
| AE 訓練的資料順序 / 雜訊 | `ae_data\|s{seed}` / `ae_noise\|s{seed}` | `scripts/train_ae.py` |
| AE 重建閘門 | `ae_gate\|s{seed}` | `scripts/train_ae.py` |
| 損失地板的潛碼取樣 | `reference\|floors` | `scripts/reference.py` |
| sanity 的兩半 / 雜訊 / FD 地板 | `sanity\|halves`、`sanity\|noise`、`fd_floor\|n{n}\|d{draw}` | `scripts/reference.py` |
| 每張 V 圖的噪音 | `figure\|{figure_id}` | `scripts/figures.py` |
| judge | 固定 12345 | `JudgeConfig.seed` |

`run_name` 在正式訓練等於模型名，smoke 時是 `smoke_{model}`（第 7.3 節）。

三個設計要點：

- `gen_seed` 刻意不依賴 `steps` 與 `w`：DDIM（η = 0）與 Euler 是確定性映射 x_T → x_0，
  步數曲線要看的是同一條軌跡隨 N 收斂；每個訓練網路一批雜訊，整組曲線就是配對比較。
- `real_ceiling_subset_seed(index)` 一定要把索引內插進字串，否則三次重複逐位元相同，
  天花板的標準差恆為 0。
- 訓練的三個亂數源分開（初始化、資料順序、雜訊），換資料順序不會連帶改變抽到的雜訊。

---

## 5. 網路（`src/genlab/nn/`）

### 5.1 `embeddings.py`

`sinusoidal_embedding(timesteps, dim, max_period=10_000.0)`：(N,) → (N, dim)。
`dim` 必須是偶數。頻率在 log 空間建成幾何級數，從 1 到 1/max_period：

```python
half = dim // 2
exponent = -math.log(max_period) * torch.arange(half, dtype=torch.float32) / half
freqs = torch.exp(exponent)
args = timesteps.to(torch.float32).unsqueeze(1) * freqs.unsqueeze(0)
return torch.cat([torch.cos(args), torch.sin(args)], dim=1)
```

輸出順序是 **[cos, sin]**（餘弦在前）。它接受浮點輸入：DDPM/DDIM 傳 int64 的 0..T−1，
Flow Matching 傳 `t × 1000` 的 float；兩者共用同一個嵌入。

`TimestepEmbedding(dim, hidden=None, sin_dim=None)`：`sinusoidal_embedding(t, sin_dim)` 接
`Linear(sin_dim, hidden) → SiLU → Linear(hidden, dim)`；`hidden` 與 `sin_dim` 預設等於 `dim`。
`sin_dim` 讓 DiT 能「正弦 256 維再 MLP 到 d」，而 U-Net 那條路徑一個位元都沒變。

`ClassEmbedding(num_classes, dim)`：`nn.Embedding(num_classes + 1, dim)`；
`self.null_index = num_classes`（= 10），也就是表的最後一列。

`ConditioningEmbedding(dim, num_classes, sin_dim=None)`：`forward(t, y) = time(t) + label(y)`。
相加而非串接，每個殘差區塊只需一個投影。U-Net 用它；DiT 自己在 forward 裡做同樣的相加。

`sincos_2d_embedding(height, width, dim)`：(height·width, dim)，`dim` 必須是 4 的倍數。
前半維度編碼列座標、後半編碼行座標，各走 `sinusoidal_embedding(arange, dim // 2)`，
攤平順序是**列優先**，必須與 `dit.patchify` 一致；不一致不會報錯，只會讓每個 patch 拿到
別人的位置。固定而非可學。

### 5.2 `blocks.py`

`normalization(channels, num_groups)`：`nn.GroupNorm`；通道數不能被群數整除時退化成
`gcd(channels, num_groups) or 1` 群。不用 BatchNorm，因為擴散的 batch 混雜各種時間步，
且取樣時 batch 大小與訓練不同。

`ResidualBlock(in_channels, out_channels, cond_dim, num_groups=8)`：

```python
h = self.conv1(F.silu(self.norm1(x)))
h = h + self.cond_proj(F.silu(cond))[:, :, None, None]   # 條件向量投影成逐通道偏置
h = self.conv2(F.silu(self.norm2(h)))
return h + self.skip(x)                                    # 通道數不同時 skip 是 1×1 conv
```

`AttentionBlock(channels, num_heads=4, num_groups=8)`：`to_qkv` 是 `Conv2d(C, 3C, 1)`，
`proj` 是 `Conv2d(C, C, 1)` 且**零初始化**（weight 與 bias），區塊在初始化時是恆等映射。

```python
qkv = self.to_qkv(self.norm(x))                                   # (B, 3C, H, W)
qkv = qkv.reshape(b, 3, heads, head_dim, n).permute(1, 0, 2, 4, 3)  # 3 × (B, heads, N, head_dim)
q, k, v = qkv[0], qkv[1], qkv[2]
scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(head_dim)
attn = torch.softmax(scores, dim=-1)
out = torch.matmul(attn, v).transpose(-1, -2).reshape(b, c, h, w)
return x + self.proj(out)
```

分數矩陣 (B·heads, N, N) 是實體張量，生成批次據此挑選。`naive_attention_reference(block, x)`
是逐頭迴圈的對照實作，測試要求兩者逐元素相符（頭軸與空間軸弄反不會改變形狀）。

`Downsample(channels)`：`Conv2d(C, C, 3, stride=2, padding=1)`。
`Upsample(channels)`：`forward(x, size)` 先 `F.interpolate(x, size=size, mode="nearest")`
再 `Conv2d(C, C, 3, padding=1)`。插值到**指定尺寸**而不是固定放大兩倍：28→14→7 回得去，
7→4→2 回不去（4 的兩倍是 8）。

### 5.3 `unet.py`

`UNet(config)`。以預設值：`channels = [64, 128, 256]`、`cond_dim = 256`。

建構順序：

1. `conditioning = ConditioningEmbedding(256, 10)`。
2. `input_conv = Conv2d(in_channels, 64, 3, padding=1)`。
3. 下行：每層 `num_res_blocks = 2` 個 `ResidualBlock(current, ch, cond_dim)`（第一個換通道），
   每個 block 後接 `AttentionBlock` 若 `level in attention_levels`（只有索引 1，即 14×14），否則
   `Identity`；每層之後 `Downsample(ch)`，最後一層是 `Identity`（瓶頸在該層解析度）。
4. 瓶頸：`mid_block1 → mid_attn（AttentionBlock）→ mid_block2`，通道 256。
5. 上行：先算 `skip_channels = [64, 64, 128, 128, 256, 256]`（下行每個 block 一項），
   `for level in reversed(range(3))`，每層 2 個 `ResidualBlock(current + skip_channels.pop(), ch, cond_dim)`
   （串接發生在 block 之前，所以輸入通道是「目前通道 + skip 通道」）；注意力同下行；
   `Upsample(ch)` 若 `level > 0`。
6. 輸出：`out_norm = GroupNorm`、`out_conv = Conv2d(64, out_channels, 3, padding=1)` **零初始化**，
   訓練一開始網路預測 ε ≡ 0，損失就是 ‖ε‖²。

`forward(x, timesteps, labels)`：

```python
cond = self.conditioning(timesteps, labels)
h = self.input_conv(x)
skips = []
for level, (blocks, attns) in enumerate(zip(self.down_blocks, self.down_attn)):
    for block, attn in zip(blocks, attns):
        h = attn(block(h, cond))
        skips.append(h)                     # 推入的是注意力之後的激活；初始 conv 的輸出不當 skip
    h = self.downsamplers[level](h)         # 下採樣後的張量不推入
h = self.mid_block2(self.mid_attn(self.mid_block1(h, cond)), cond)
for blocks, attns, upsampler in zip(self.up_blocks, self.up_attn, self.upsamplers):
    for block, attn in zip(blocks, attns):
        h = attn(block(torch.cat([h, skips.pop()], dim=1), cond))
    if not isinstance(upsampler, nn.Identity):
        target = skips[-1].shape[-2:]       # 對齊到下一個要串接的 skip
        h = upsampler(h, (int(target[0]), int(target[1])))
assert not skips
return self.out_conv(F.silu(self.out_norm(h)))
```

6 個 skip 推入、6 個消耗。屬性 `null_label_index` 回傳 `conditioning.label.null_index`，
是取樣器對模型的唯一額外要求（`cfg.ConditionalModel`）。

同一個類別在 28×28（像素，`in/out = 1`）與 7×7（潛空間，`in/out = 4`）上都能跑，
後者的解析度序列是 7 → 4 → 2。實測參數量見 `results/reference/unet_params.json`。

### 5.4 `dit.py`

`patchify(x, p)`：(B, C, H, W) → (B, L, C·p·p)，列優先：

```python
x = x.reshape(b, c, grid_h, p, grid_w, p).permute(0, 2, 4, 1, 3, 5)
return x.reshape(b, grid_h * grid_w, c * p * p)
```

`unpatchify(tokens, p, grid_h, grid_w, channels)` 是精確的逆運算
（`reshape(b, gh, gw, C, p, p).permute(0, 3, 1, 4, 2, 5)`）。預設 28×28、p = 2 給 196 個 4 維 token。

`modulate(x, shift, scale) = x · (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)`。
寫成 `1 + scale`，「scale 的投影輸出 0」才對應恆等映射，零初始化才有意義。

`Attention(dim, num_heads)`：作用在 (B, L, D) 上，`qkv = Linear(D, 3D)`、`proj = Linear(D, D)`，
沒有正規化與殘差（由外面的 adaLN-Zero 負責）：

```python
qkv = self.qkv(x).reshape(b, L, 3, heads, head_dim).permute(2, 0, 3, 1, 4)
q, k, v = qkv[0], qkv[1], qkv[2]
scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(head_dim)
out = torch.matmul(torch.softmax(scores, dim=-1), v).transpose(1, 2).reshape(b, L, D)
return self.proj(out)
```

`DiTBlock(dim, num_heads, mlp_ratio)`：兩個 `LayerNorm(dim, elementwise_affine=False, eps=1e-6)`、
`Attention`、MLP `Linear(d, 4d) → GELU(approximate="tanh") → Linear(4d, d)`，以及
`modulation = Sequential(SiLU(), Linear(d, 6d))`，其 Linear 的 weight 與 bias **零初始化**。

```python
shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.modulation(c).chunk(6, dim=1)
x = x + gate_a.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_a, scale_a))
x = x + gate_m.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_m, scale_m))
```

零初始化讓六個向量全為 0：scale 0 是恆等調變、gate 0 關掉兩個殘差分支，整個 block 是恆等映射。

`FinalLayer(dim, patch_size, out_channels)`：`LayerNorm` 無 affine、`linear = Linear(d, p·p·C)`、
`modulation = Sequential(SiLU(), Linear(d, 2d))`；`linear` 與 `modulation[1]` 都零初始化。
只歸零 block 的 gate 而讓最後一層帶隨機權重，初始輸出仍是 0，但一旦某個 block 開始作用，
最後一層的隨機性就直接進入輸出。

`DiT(config)`：

- `grid = 28 // 2 = 14`，`num_patches = 196`；`null_label_index = config.num_classes`（普通屬性）。
- `patch_embed = Linear(C·p·p, d)`。
- `pos_embed` 是 **非持久 buffer**（`register_buffer(..., persistent=False)`）：跟著 `.to(device)` 搬，
  不進 optimizer，**不算進參數量**，而參數量正是軸向 D 要配平的量。
- `time = TimestepEmbedding(d, sin_dim=256)`、`label = ClassEmbedding(10, d)`。
- `blocks = depth × DiTBlock`、`final = FinalLayer(d, p, C)`。

```python
def forward(self, x, t, y):
    tokens = self.patch_embed(patchify(x, p)) + self.pos_embed
    c = self.time(t) + self.label(y)
    for block in self.blocks:
        tokens = block(tokens, c)
    return unpatchify(self.final(tokens, c), p, self.grid, self.grid, C)
```

介面與 `UNet` 相同，輸出與 x 同形狀；網路只預測 ε，沒有學習變異數的頭，損失與基準逐字相同。
零初始化的四個位置（`DiTBlock.modulation[1]`、`FinalLayer.linear`、`FinalLayer.modulation[1]`，
加上 U-Net 側的 `AttentionBlock.proj` 與 `UNet.out_conv`）合起來保證「初始化時輸出恰好為 0」，
這是 `tests/test_dit.py` 釘住的性質。`naive_attention_reference` 同樣是測試用的逐頭對照。

### 5.5 `autoencoder.py`

這裡的 `ResidualBlock(channels, num_groups)` 與 `blocks.ResidualBlock` 是不同的類別：無條件，
`h = conv1(silu(norm1(x))); h = conv2(silu(norm2(h))); return h + x`。

`Encoder`：三個階段，`stride = 1 if index == 0 else 2`，所以 28 → 28 → 14 → 7；每階段
`Conv2d(in, out, 3, stride, 1) → GroupNorm → SiLU → ResidualBlock`；最後
`to_moments = Conv2d(128, 2·z_ch, 1)`，`moments.chunk(2, dim=1)` 得 `(mu, logvar)`，各 (B, 4, 7, 7)。

`Decoder`：`from_latent = Conv2d(z_ch, 128, 1)`；通道倒序 [128, 64, 32]，每級
`ResidualBlock → GroupNorm → SiLU`，非最後一級再接 `_UpsampleConv`（最近鄰放大 2 倍後
`Conv2d(in, out, 3, 1)`），7 → 14 → 28；`to_image = Conv2d(32, 1, 3, 1)`。**最後一層線性、沒有 tanh**。

```python
def kl_divergence(mu, logvar):   # (B,)，逐張影像在潛碼維度加總
    return 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).flatten(1).sum(dim=1)

@staticmethod
def reparameterise(mu, logvar, generator=None):
    std = (0.5 * logvar).exp()
    noise = torch.randn(mu.shape, generator=generator, device=mu.device, dtype=mu.dtype)
    return mu + std * noise

def ae_loss(reconstruction, target, mu, logvar, beta_kl):
    per_image_mse = (reconstruction - target).pow(2).flatten(1).sum(dim=1)   # 像素加總
    per_image_kl = kl_divergence(mu, logvar)                                  # 潛碼加總
    loss = (per_image_mse + beta_kl * per_image_kl).mean()                    # 對批次取平均
    return loss, {"mse": ..., "kl": ..., "loss": ...}   # 三個 detach 後的 float，只供記錄
```

「像素加總對潛碼加總」是 β_kl = 1e-4 唯一有意義的慣例；改成平均就等於換了 β_kl。
`Autoencoder.forward(x, generator)` = encode → reparameterise → decode，回傳 `(recon, mu, logvar)`。

### 5.6 `classifier.py`

`Classifier(config)`：對 `zip(channels, pool_after)` 的每一對建
`Conv2d(in, ch, 3, 1) → BatchNorm2d → ReLU(inplace)`，`pool` 為真時再接 `MaxPool2d(2)`，
所以 28 → 14 → 7，第三個 block 維持 7×7；`AdaptiveAvgPool2d(4)`；
`fc1 = Linear(128·4·4 = 2048, 256)`；`Dropout(0.5)`；`fc2 = Linear(256, 10)`。

```python
def embed(self, x):      # 256 維特徵：ReLU 之後、dropout 之前
    h = self.pool(self.features(x))
    return torch.relu(self.fc1(h.flatten(1)))

def forward(self, x):
    return self.fc2(self.dropout(self.embed(x)))
```

模組層的 `predict(model, images, batch_size=512)` 與 `embed(model, images, batch_size=512)`
都是 `@torch.no_grad()` 且先 `model.eval()`（BatchNorm 在 train 模式會用當批統計量，
特徵就隨批次組成而變）。`accuracy`、`per_class_accuracy`（類別無樣本時 `nan`）、
`confusion_matrix(predictions, targets)`：**列是 targets、行是 predictions**，以
`index = targets · 10 + predictions` 做 `scatter_add_`。

這一個網路身兼三職：judge（TRTS 的裁判）、每格從頭訓練的 TSTR 分類器、FD/PRDC 的特徵空間。
所以 TRTS、FD、density、coverage 共用同一個失效模式，這是 caption 必須寫明的代價。

---

## 6. 擴散數學（`src/genlab/diffusion/`）

### 6.1 `schedule.py`

`NoiseSchedule(config, device)`。全部先在 float64 建表，再以 `to32` 轉成 float32 放到裝置上
（ᾱ_T 小到 1e-5 量級，連乘的累積誤差在 float32 下可見）。

```python
betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
# 檢查每個 β 落在 (0, 1)，否則 ValueError（β ≥ 1 會讓 ᾱ 變號、√ᾱ 成 NaN）
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])        # ᾱ_{-1} := 1
posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)   # β̃_t
posterior_coef_x0 = betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
posterior_coef_xt = (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)
```

存的屬性（全部 (T,)）：`betas`、`alphas`、`alphas_cumprod`、`alphas_cumprod_prev`、
`sqrt_alphas_cumprod`、`sqrt_one_minus_alphas_cumprod`、`posterior_variance`、
`posterior_coef_x0`、`posterior_coef_xt`（v1.0 另有一個沒有人讀的 `posterior_log_variance`，Phase 9 刪除）。
索引約定 t ∈ 0..T−1 且 ᾱ_{−1} := 1，於是 β̃_0 = 0（t = 0 不加雜訊），DDIM 最後一步的 ᾱ_prev 也良定義。

方法：

- `_gather(values, t, ndim)`：依 t 取值並補尾端維度以便與 (B, C, H, W) 廣播。
- `q_sample(x0, t, noise) = √ᾱ_t · x0 + √(1−ᾱ_t) · noise`。`noise` 一定由呼叫端傳入，
  因為損失要拿同一個 ε 當目標。
- `predict_x0_from_eps(x_t, t, eps) = (x_t − √(1−ᾱ_t) · eps) / √ᾱ_t`。
  1/√ᾱ_t 在 t 接近 T 時很大（T = 1000 的協定下約 158），ε 的小誤差在此被放大；§4.6 規定不對 x̂_0 做 clip。
- `posterior(x0, x_t, t)` 回傳 `(coef_x0 · x0 + coef_xt · x_t, posterior_variance[t])`。
- `sample_timesteps(n, generator, device)`：`torch.randint(0, T, (n,), dtype=int64)`，均勻。
- `to(device)` 重新建構一份。

### 6.2 `cfg.py`

`ConditionalModel` Protocol：`null_label_index: int` 加 `__call__(x, t, y) -> Tensor`。

```python
def guided_prediction(model, x, t, y, w):
    if w == 1.0:
        return model(x, t, y)                    # 純條件，一次前向
    n = x.shape[0]
    null = torch.full_like(y, model.null_label_index)
    out = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, null]))   # 一次前向
    out_c, out_u = out[:n], out[n:]
    return out_u + w * (out_c - out_u)
```

慣例：w = 1 代表不加 guidance（對應 CFG 原文的 w_paper = 0，w = 1 + w_paper），w = 0 是純無條件。
w = 1 的短路是 NFE 公式 `steps × (2 if w ≠ 1 else 1)` 的來源。條件與無條件沿 batch 維串接
一次前向，條件的那一半在前。被 guide 的量對 DDPM/DDIM 是 ε、對 Flow Matching 是速度 v。

```python
def drop_labels(labels, p_uncond, null_index, generator=None):
    mask = torch.rand(labels.shape, device=labels.device, generator=generator) < p_uncond
    return torch.where(mask, torch.full_like(labels, null_index), labels)
```

逐樣本獨立丟棄。即使 `p_uncond = 0` 也抽一次亂數，generator 的消耗才與訓練那 12 個網路時
逐位元相同。

### 6.3 `ddpm.py`

```python
def ddpm_loss(model, x0, labels, schedule, generator):
    t = schedule.sample_timesteps(x0.shape[0], generator, x0.device)
    noise = torch.randn(x0.shape, generator=generator, device=x0.device, dtype=x0.dtype)
    x_t = schedule.q_sample(x0, t, noise)
    predicted = model(x_t, t, labels)
    return torch.nn.functional.mse_loss(predicted, noise)   # 等權重、全元素平均
```

`labels` 由呼叫端先經 `drop_labels`。`t` 以 int64 傳給模型。

`ancestral_sample(model, schedule, shape, labels, *, w, generator, device, x_init=None, on_step=None)`，
`@torch.no_grad()`：

```python
x = torch.randn(shape, generator=generator, device=device, dtype=torch.float32)  # 或 x_init.to(device)
for step in reversed(range(schedule.num_timesteps)):          # 全部 T 步
    t = torch.full((n,), step, device=device, dtype=torch.int64)
    eps = guided_prediction(model, x, t, labels, w)
    x0_hat = schedule.predict_x0_from_eps(x, t, eps)
    mean, variance = schedule.posterior(x0_hat, x, t)
    if step > 0:
        x = mean + variance.sqrt() * torch.randn(x.shape, generator=generator, ...)
    else:
        x = mean                                              # β̃_0 = 0，最後一步無雜訊
    if on_step is not None:
        on_step(step, x)                                      # V6 軌跡圖的鉤子，傳擴散時間步
```

`shape` 必須由呼叫端給定（取樣器不知道自己在像素還是潛空間），輸出不 clamp。

### 6.4 `ddim.py`

```python
def ddim_timesteps(num_timesteps, steps):
    points = torch.linspace(0, num_timesteps - 1, steps, dtype=torch.float64)
    return sorted({int(round(float(p))) for p in points}, reverse=True)   # 四捨五入、去重、降冪
```

去重是必要的：重複的 t 會讓 ᾱ_prev = ᾱ_t，σ 裡的 `1 − ᾱ_t/ᾱ_prev = 0`，整步空轉。序列以 T−1 開頭、0 結尾。

```python
def ddim_coefficients(alpha_t, alpha_prev, eta):   # 全程 float64
    sigma = eta * sqrt((1 - a_prev) / (1 - a_t)) * sqrt(1 - a_t / a_prev)
    direction = sqrt((1 - a_prev - sigma**2).clamp_min(0.0))   # η = 1、t = 0 時恰為 0，防浮點負值
    return a_prev.sqrt(), direction, sigma
```

Song et al. 式 12：`x_prev = √ᾱ_prev · x̂_0 + √(1 − ᾱ_prev − σ²) · ε̂ + σ · z`。η = 1 且走完整序列時
σ = √β̃_t、均值等於 DDPM 後驗均值，這是 `tests/test_ddim.py` 的恆等式測試；協定只用 η = 0。
抽成獨立函式是為了讓測試直接比對係數，而不是只比最終影像。

`ddim_sample(model, schedule, shape, labels, *, steps, w, generator, device, eta=0.0, x_init=None, on_step=None)`：

```python
sequence = ddim_timesteps(schedule.num_timesteps, steps)
alphas_cumprod = schedule.alphas_cumprod.to(device)
for index, step in enumerate(sequence):
    t = torch.full((n,), step, dtype=torch.int64)
    alpha_t = alphas_cumprod[step]
    alpha_prev = alphas_cumprod[sequence[index + 1]] if index + 1 < len(sequence) else ones(())  # 最後一步 ᾱ_prev = 1
    eps = guided_prediction(model, x, t, labels, w)
    x0_hat = schedule.predict_x0_from_eps(x, t, eps)
    prev_sqrt, direction_coef, sigma = ddim_coefficients(alpha_t, alpha_prev, eta)
    x = prev_sqrt.to(x.dtype) * x0_hat + direction_coef.to(x.dtype) * eps
    if eta > 0.0 and index + 1 < len(sequence):
        x = x + sigma.to(x.dtype) * torch.randn(...)
    if on_step is not None:
        on_step(step, x)
```

### 6.5 `flow.py`

`TIME_SCALE = 1000.0` 是寫死的常數，**不是** `schedule.num_timesteps`：Flow Matching 沒有排程，
smoke 的 T = 50 不影響它。正弦嵌入為 0..T−1 的量級設計，直接餵 [0, 1) 會讓全部頻率擠在週期開頭。

```python
def flow_loss(model, x1, labels, generator):        # 沒有 schedule 參數
    x0 = torch.randn(x1.shape, generator=generator, ...)               # 雜訊端
    t = torch.rand(n, generator=generator, ...)                        # 逐樣本 U[0, 1)
    t_b = t.view(n, 1, 1, 1)
    x_t = (1.0 - t_b) * x0 + t_b * x1                                  # 直線路徑
    target = x1 - x0                                                   # 常數速度
    predicted = model(x_t, t * TIME_SCALE, labels)                     # float 時間
    return torch.nn.functional.mse_loss(predicted, target)
```

`euler_sample(model, shape, labels, *, steps, w, generator, device, x_init=None, on_step=None)`：

```python
dt = 1.0 / steps
for index in range(steps):
    t = torch.full((n,), index * dt * TIME_SCALE, dtype=x.dtype)   # t = 0, 1/N, ..., (N-1)/N，在區間起點取速度
    velocity = guided_prediction(model, x, t, labels, w)
    x = x + dt * velocity
    if on_step is not None:
        on_step(index + 1, x)                                      # 這裡傳的是已完成步數，x 在 t = k/N
```

`x_init` 在這裡是 x_0（雜訊端），不是 DDIM 的 x_T；同一個高斯抽樣在路徑的相反兩端，V5 與 V10
共用同一個張量靠的就是這件事。詮釋上的限制（§1.2）：目標、機率路徑、一階積分器一起換掉，
Euler 對 DDIM 的差距不能只歸給目標。

### 6.6 `latent.py`

`LatentWrapper(autoencoder, scale_factor)` **刻意不是 `nn.Module`**：它不含可訓練參數；做成
Module 會讓自編碼器出現在 `model.parameters()`，擴散的參數量與 optimizer 的參數群組都會把
第一階段算進去，而 §4.7 要求主表的參數欄只算擴散網路。建構時把自編碼器 `eval()` 並對每個
參數 `requires_grad_(False)`。

- `latent_shape` 屬性：`(z_channels, image_size // 4, image_size // 4)`，由自編碼器的設定算出（編碼器固定降採樣兩次）：
  MNIST 是 (4, 7, 7)，CIFAR-10 主資料集是 (12, 8, 8)。v1.0 時 7×7 是寫死的，Phase 11 改成讀設定。
- `encode(images, *, sample=True, generator=None)`（`no_grad`）：
  `mu, logvar = ae.encode(images)`；`z = reparameterise(mu, logvar, generator) if sample else mu`；
  回傳 `z * scale_factor`。
- `decode(latents)`（`no_grad`）：`ae.decode(latents / scale_factor)`。

`load_latent_wrapper(path, config, device)`：`torch.load` 後讀 `payload["model"]` 與
`payload["scale_factor"]`。`scale_factor` 一律跟 checkpoint 走、不重算。

```python
def latent_loss_fn(wrapper, schedule, loss_fn, p_uncond, null_index):
    def wrapped(model, images, labels, generator):
        latents = wrapper.encode(images, sample=True, generator=generator)   # 每步重新編碼（on the fly）
        dropped = drop_labels(labels, p_uncond, null_index, generator)
        return loss_fn(model, latents, dropped, schedule, generator)
    return wrapped
```

亂數消耗順序固定：編碼（重參數化雜訊）→ 標籤丟棄 → 內層損失（時間步、ε）。每步重新編碼而不是
預先編碼整個資料集，否則每張影像只有一個固定的後驗樣本，目標分布比真正的後驗窄。

不 clamp 的理由：縮放後的潛碼大致單位變異，P(|Z| > 1) = 31.7% 的座標會被 clamp 到 [-1, 1] 截斷。

---

## 7. 訓練：一個迴圈、四個模型

### 7.1 `training.train()` 逐步

簽名：

```python
train(*, model_factory, model_name, train_seed, split, loss_fn, config, device,
      resume=False, log_path=None, extra_checkpoint_fields=None, loss_curve_stride=100,
      snapshot_epochs=(), snapshot_fn=None) -> dict
```

`loss_fn` 的型別是 `Callable[[nn.Module, Tensor, Tensor, torch.Generator], Tensor]`。
收的是**工廠函式**而不是已建好的模型：§4.5 要求初始化由訓練種子決定，模型若在外面建好，
播種就發生在初始化之後。

執行順序：

1. `last_path, final_path = checkpoint_paths(model_name, train_seed)` =
   (`checkpoints/{name}_s{seed}_last.pt`, `checkpoints/{name}_s{seed}.pt`)。
2. **先播種再建構**：`seed_everything(train_seed)`；`model = model_factory().to(device)`。
3. `optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, betas=(0.9, 0.999), weight_decay=0.0)`。
   沒有學習率排程、沒有 warm-up。
4. `ema = EMA(model, 0.999)`：shadow 是初始化模型的 deepcopy，從第一步就開始平均，
   沒有起始延遲、沒有偏差修正。
5. 兩個 generator：`data_gen`（CPU，種子 `data|{name}|s{seed}`）、`noise_gen`（訓練裝置，種子 `noise|{name}|s{seed}`）。
6. `curve = LossCurve(100)`；CUDA 時 `reset_peak_memory_stats`。
7. **續跑**（`resume and last_path.exists()`）：載回 `model`、`ema`、`optimizer`、`step`、`epoch`、
   `total_seconds`、`peak_vram_bytes`、`loss_curve_state`、`data_generator_state`、
   `noise_generator_state`（非 CPU 的狀態張量先搬回 CPU 再 `set_state`）。續跑與一路跑完是同一條軌跡。
8. `per_epoch = steps_per_epoch(len(split), 128, True)`（正式 468）；`total_steps = per_epoch × 40`。
9. `model.train()`；`for epoch in range(state.epoch, config.epochs)`。
10. 每個 epoch：`epoch_start = perf_counter()`；對 `iter_batches(split, 128, generator=data_gen, drop_last=True)` 的每批：

    ```python
    loss = loss_fn(model, images, labels, noise_gen)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if config.grad_clip is not None:                                        # VAE 的 grad_clip 是 None，不裁（§4.5）
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)   # 擴散：全域範數裁到 1.0
    optimizer.step()
    ema.update(model)                                                       # 每步更新
    state.step += 1
    value = float(loss.detach()); epoch_losses.append(value); curve.add(state.step, value)
    log_rows.append((epoch, state.step, value))
    ```

11. epoch 結束：`state.epoch = epoch + 1`；`elapsed` 累加進 `state.total_seconds`；
    更新 `peak_vram_bytes`（`max_memory_allocated`）；印一行
    `epoch {e}/{E}  loss {mean:.5f}  {elapsed:.1f}s  step {step}`（`flush=True`）。
12. 寫 `_last.pt`（每個 epoch 覆寫），payload 鍵：`model`、`ema`、`optimizer`、`step`、`epoch`、
    `total_seconds`、`train_seed`、`data_generator_state`、`noise_generator_state`、
    `loss_curve_state`、`peak_vram_bytes`，加上 `extra_checkpoint_fields`。
13. **快照鉤子**：`if snapshot_fn is not None and state.epoch in snapshot_epochs: run_snapshot(snapshot_fn, ema.shadow, state.epoch, model)`。
    它放在 `elapsed` 算完之後，所以快照時間不進 `total_seconds`。
14. 預算跑完才寫 `final_path`，鍵只有 `model`、`ema`、`optimizer`、`step`、`epoch`、
    `total_seconds`、`train_seed`（加 `extra_checkpoint_fields`）。取樣與評估只讀這一個檔，
    它的存在本身代表「跑完完整預算」。
15. CSV 日誌：`log_path` 以 append 模式打開，檔案不存在時才寫表頭 `epoch,step,loss`，每個
    optimiser step 一列。
16. 回傳摘要：`params`、`steps`、`expected_steps`、`steps_per_epoch`、`epochs`、`final_loss`、
    `last_epoch_mean_loss`、`total_seconds`、`epoch_seconds`（本次執行的逐 epoch 秒數）、
    `loss_curve`、`loss_curve_stride`、`peak_vram_bytes`、`snapshot_epochs`、`checkpoint`。

輔助類別：

```python
class EMA:
    def update(self, model):   # @torch.no_grad()
        for ema_param, param in zip(self.shadow.parameters(), model.parameters()):
            ema_param.mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)   # ema ← d·ema + (1−d)·new
        for ema_buf, buf in zip(self.shadow.buffers(), model.buffers()):
            ema_buf.copy_(buf)                                                         # buffer 直接複製
```

decay 0.999 對應約 1000 步的有效視窗，涵蓋 18,720 步的最後約 5%。

```python
class LossCurve:
    def add(self, step, loss):
        bucket = (step - 1) // self.stride     # step 從 1 起算
        ...累加 sums[bucket]、counts[bucket]
    def values(self): return [total / count for ...]   # 正式預算 188 個點
```

它是可續跑狀態的一部分：中斷後前半段的逐步損失已不在記憶體裡。

```python
def run_snapshot(snapshot_fn, ema_model, epoch, model):
    cpu_state = torch.get_rng_state(); cuda_states = torch.cuda.get_rng_state_all() if available
    try:
        snapshot_fn(ema_model, epoch)
    finally:
        torch.set_rng_state(cpu_state); torch.cuda.set_rng_state_all(cuda_states)
        model.train()
```

三個保證：全域 RNG 前後存還（即使回呼拋例外）、用 EMA 權重取樣、結束後把模型放回 `train()`。

`load_ema_model(model, checkpoint, device)`：載入 `payload["ema"]`，`.to(device).eval()`。
所有取樣與評估都經過它，不會有腳本誤用原始權重。

### 7.2 續跑語意

`scripts/train.py --resume` 傳 `resume=True`；`reproduce.sh` 的 train 階段自動判斷：最終
checkpoint 與訓練摘要都在就跳過，只有 `_last.pt` 就加 `--resume`，否則從頭訓練。
訓練摘要 JSON 以 `overwrite=True` 寫，CSV 是 append，所以重訓同一個網路前要先刪 CSV，
否則會留下兩次執行的混合（CHANGELOG 的 Phase 1F 任務 5 就這樣處理過）。

### 7.3 `scripts/train.py` 的分派

旗標：`--model {ddpm_unet_pixel, fm_unet_pixel, ddpm_unet_latent, ddpm_dit_pixel}`（必填）、
`--train-seed {0, 1, 2}`（必填）、`--resume`、`--smoke`。Phase 11 起 `--model` 另接受四個預算探針名
（`ddpm_unet_pixel_b2`、`ddpm_unet_pixel_b4`、`ddpm_dit_pixel_b2`、`ddpm_dit_pixel_b4`，只在 CIFAR-10 的先導目錄有意義，第 17.4 節）。

`run_name = f"smoke_{model}" if smoke else model`，它同時決定 checkpoint 檔名與兩個 generator
的種子鍵；smoke 的 checkpoint 必須與正式分開，否則隨手一次 `--smoke` 會覆寫正式權重。

資料：`load_split("train", device)`；smoke 時 `per_class_subset(split, 512 // 10 = 51, seed=train_seed)`
（實得 510 張）。`schedule = NoiseSchedule(profile.schedule, device)` 無條件建構，對 Flow Matching 是死的。

四個模型各換掉哪一行：

| `--model` | 網路 | 損失 | 快照取樣器 | 輸入空間 |
|---|---|---|---|---|
| `ddpm_unet_pixel` | `UNet(profile.unet)` | `ddpm_loss` | DDIM-50 | 像素 (1, 28, 28) |
| `fm_unet_pixel` | `UNet(profile.unet)`（完全相同） | `flow_loss` | Euler-50 | 像素 |
| `ddpm_unet_latent` | `UNet(replace(profile.unet, in_channels=4, out_channels=4))` | `latent_loss_fn(wrapper, schedule, ddpm_loss, ...)` | DDIM-50 後 `wrapper.decode` | 潛碼 (4, 7, 7) |
| `ddpm_dit_pixel` | `DiT(profile.dit)` | `ddpm_loss` | DDIM-50 | 像素 |

上表是 MNIST 的形狀與 v1.0 的寫法。Phase 8 起網路由 `registry.build_network(model, profile)` 建（潛空間的通道數取
`profile.ae.z_channels`，第 16.1 節），形狀讀 profile（CIFAR-10 見第 17.2 節），建出來的東西與表相同。

`training.train()` 一行都不改。損失的組裝在 Phase 10 由 `train.py` 的 `main()` 搬進 `registry.training_loss_fn(name, profile, schedule=..., wrapper=...)`
（第 16.11 節），`train.py` 與 `train_cost.py` 問同一個地方；邏輯沒有變，寫成當時的樣子是：

```python
null_index = profile.unet.num_classes          # = 10，從設定取，模型此時還沒建
def pixel_loss_fn(net, images, labels, generator):   # 現在是 training_loss_fn 裡的 epsilon_loss 與 velocity_loss
    dropped = drop_labels(labels, p_uncond, null_index, generator)
    if is_flow:
        return flow_loss(net, images, dropped, generator)
    return ddpm_loss(net, images, dropped, schedule, generator)
loss_fn = latent_loss_fn(wrapper, schedule, ddpm_loss, p_uncond, null_index) if is_latent else pixel_loss_fn
```

潛空間模型載入 `checkpoints/ae_s0.pt`（smoke 為 `smoke_ae_s0.pt`），**不跟 `--train-seed` 走**：
三個軸向 C 種子共用同一個 `ae_s0`（§4.8），軸向 C 的 ± 因此只量擴散階段的變異。

V9 快照：`snapshot_labels = arange(10).repeat_interleave(4)`（40 張，每類 4 張）；
`snapshot_noise` 只抽一次（種子 `figure|V9`），每個 epoch 重複使用；`snapshot_fn` 以
`profile.figures.vis_steps` 與 `vis_w`、一個 `manual_seed(0)` 的本地 generator、`x_init=snapshot_noise`
呼叫 `ddim_sample`（ε 模型）或 `euler_sample`（Flow），潛空間再 `wrapper.decode`，最後
`save_image_grid(from_uint8(to_uint8(images)), samples/{run_name}_s{seed}/epoch_{e}.png, nrow=4)`，
走與生成集合相同的量化路徑。

訓練結束後把摘要加上 `model`、`train_seed`、`metadata_block(...)` 寫成
`results/train/{model}_s{seed}.json`（`overwrite=True`）；smoke 不寫 JSON。

### 7.4 軸向 C 第一階段：`scripts/train_ae.py`

刻意不共用 `training.train()`：配方不同（Adam 而非 AdamW、30 而非 40 epoch、無 EMA、
損失需要 μ 與 log σ²）。共用的是 `iter_batches` 與 `seed_everything`。

旗標：`--train-seed {0,1,2}`（預設 0）、`--gate`（只跑閘門不訓練）、`--smoke`。
`run_name = "ae_s{seed}"`（smoke 為 `smoke_ae_s{seed}`）。

訓練迴圈：

```python
seed_everything(args.train_seed); model = Autoencoder(profile.ae).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)          # 無 weight decay、無裁剪、無排程
data_gen = Generator("cpu").manual_seed(derive_seed(f"ae_data|s{seed}"))
noise_gen = Generator(device).manual_seed(derive_seed(f"ae_noise|s{seed}"))
for epoch in range(30):
    for images, _ in iter_batches(train_split, 128, generator=data_gen, drop_last=True):   # 標籤丟掉，無條件
        recon, mu, logvar = model(images, noise_gen)
        loss, parts = ae_loss(recon, images, mu, logvar, beta_kl=1e-4)
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
```

訓練後：

- `reconstruction_metrics(model, test_split, batch_size=512)`：以 `decode(mu)`（均值，不取樣）算
  `test_mse_per_image`、`test_mse_per_pixel`、`test_psnr_db`（先把 [-1, 1] 的平方誤差除以 4 換到
  [0, 1] 尺度再算 `10·log10(1/mse)`，否則會多 6.02 dB）、`test_kl_per_image`。
- `measure_scale_factor(model, train_split, seed=ae_scale_seed(seed), batch_size=512, device)`：
  對訓練集一遍（`shuffle=False, drop_last=False`），每批 `encode → reparameterise`（**後驗樣本**，不是均值），
  累加 `z.pow(2).sum()` 與元素數，`std = sqrt(total / count)`（二階原點矩；KL 把均值拉向 0），
  回傳 `(1 / std, std)`。用均值會高估 scale_factor，因為擴散配的是後驗樣本。
- checkpoint `checkpoints/{run_name}.pt` 只有四個鍵：`model`、`config`（`AEConfig`）、
  `scale_factor`、`train_seed`。沒有 optimizer 與 generator 狀態，這一階段不支援續跑。
- 結果 JSON `results/train/{run_name}.json`（`overwrite=True`）：`kind = "autoencoder"`、
  `train_seed`、`params`、`params_decoder`、`epochs`、`final_loss`、`epoch_losses`、
  `ae_train_seconds`、`scale_factor`、`latent_std`、四個測試集重建指標、`metadata`。
- 最後執行 `run_gate` 並回傳它的退出碼。smoke 只寫 checkpoint，不寫 JSON、不跑閘門。

**重建閘門**（§5 Phase 3 任務 2）`run_gate(model, profile, device, train_seed)`：需要
`results/reference/real_ceiling.json`、`judge.json` 與 `checkpoints/judge.pt`。
`reconstruct()` 走 `encode → reparameterise → decode`（後驗取樣，因為取樣時解碼器拿到的是擴散
產生的碼）。兩個條件：

1. 對 `per_class_subset(train, 1000, seed=real_ceiling_subset_seed(0))` 重建後跑同一套 `tstr`
   （種子 `real_ceiling_tstr_seed(0)`），`tstr_gap = (ceiling_mean − gate_tstr) × 100 ≤ 1.0 pp`。
2. judge 讀重建後的測試集，`judge_gap = (judge_reference − judge_accuracy) × 100 ≤ 0.5 pp`。

閘門排除的是「第一階段丟掉太多資訊」這個替代解釋；失敗時印出 β_kl 與 epoch 數請作者決定
（兩者都是 protocol constant）。

### 7.5 judge：`scripts/reference.py --judge`

`eval.classifier_metrics.train_classifier(split, *, epochs, lr, batch_size, seed, device, cosine_decay=True, config=None, verbose=False)`：

```python
seed_everything(seed); model = Classifier(config).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
scheduler = CosineAnnealingLR(optimizer, T_max=epochs) if cosine_decay else None
generator = torch.Generator("cpu").manual_seed(seed)
for epoch in range(epochs):
    for images, labels in iter_batches(split, batch_size, generator=generator, drop_last=False):
        loss = cross_entropy(model(images), labels); zero_grad; backward; step
    scheduler.step()          # 每個 epoch 一次
model.eval()
```

judge 用完整真實訓練集、20 epoch、batch 64、lr 1e-3 cosine、seed 12345；測試準確率低於 99% 時
印 `FAIL` 並回傳 1（`enforce_min_accuracy` 為真時）。存 `checkpoints/judge.pt`（`model`、`config`、`seed`）
與 `results/reference/judge.json`（`kind`、`test_accuracy`、`test_per_class`、`test_confusion`、
`train_accuracy`、`train_seconds`、`params`、`epochs`、`final_loss`、`epoch_losses`、`metadata`）。
**同一個 `train_classifier` 也是每格 TSTR 的分類器**，只差資料與種子；配方若有任何不同，
真實天花板就不是天花板。`load_judge` 集中處理載入並固定 `eval()`。

### 7.6 訓練產物與命名

| 產物 | 路徑 | 入版控 |
|---|---|---|
| 擴散網路續跑點 | `checkpoints/{model}_s{seed}_last.pt` | 否 |
| 擴散網路最終檔（EMA 在 `ema` 鍵） | `checkpoints/{model}_s{seed}.pt` | 否 |
| 自編碼器 | `checkpoints/ae_s0.pt` | 否 |
| judge | `checkpoints/judge.pt` | 否 |
| 訓練摘要 | `results/train/{model}_s{seed}.json`、`results/train/ae_s0.json` | 是 |
| 逐步損失 | `results/train/{model}_s{seed}.csv` | 否（`.gitignore`） |
| 訓練途中快照 | `samples/{model}_s{seed}/epoch_{e}.png` | 否 |

---

## 8. 生成（`src/genlab/generate.py`、`scripts/sample.py`）

### 8.1 `generate_set`

```python
generate_set(sampler, *, sample_shape, n_per_class, batch_size, gen_seed, w, device,
             to_pixels=None, on_batch=None) -> (uint8 images, labels, generation)
```

`sampler` 符合 `SamplerFn` Protocol：`__call__(*, shape, labels, w, generator, device)`。
`sample_shape` 是單張樣本的形狀（像素 (1, 28, 28)、潛空間 (4, 7, 7)），批次維在這裡補。

```python
labels = balanced_labels(n_per_class, device)        # arange(10).repeat_interleave(n)，不打散
generator = torch.Generator(device).manual_seed(gen_seed)   # 一個 generator 跨全部批次
for start in range(0, len(labels), batch_size):
    chunk_labels = labels[start : start + batch_size]
    torch.cuda.synchronize(); t0 = perf_counter()
    samples = sampler(shape=(len(chunk_labels), *sample_shape), labels=chunk_labels, w=w, generator=generator, device=device)
    torch.cuda.synchronize(); seconds += perf_counter() - t0        # 只量取樣器那一段
    pixels = samples if to_pixels is None else to_pixels(samples)   # 軸向 C：unscale + decode
    stats.update(pixels)                                            # ClipStats 在 clamp 前的像素張量上取
    chunks.append(to_uint8(pixels).cpu())                           # clamp 與量化只在這裡
    on_batch(done, total, seconds)                                  # 可選的進度回呼
```

`generation` 區塊：`generation_seconds`、`generation_seconds_per_image`、`generation_batch`、
`clip_fraction`、`max_abs`、`nonfinite_count`、`peak_vram_bytes`（CPU 為 None）。

`utils.ClipStats` 的定義：`UINT8_STEP = 2 / 255`；對有限值計 `excess = |v| − 1`，
`outside += (excess > UINT8_STEP).sum()`；`clip_fraction = outside / total`；`max_abs` 只在有限值上取；
非有限值另計。門檻是「越界超過一個 uint8 階」而不是「越界」，因為 MNIST 的黑色背景正好坐在
−1.0 邊界上，任何以邊界為門檻的統計都會被背景淹沒。

### 8.2 儲存與讀回

- `generated_root(smoke)`：`generated/smoke/` 或 `generated/`。smoke 的 `step_grid = (10,)`
  會產生真實的矩陣 cell id，共用目錄會讓 100 張影像悄悄取代 10,000 張。`evaluate.py` 與
  `run_matrix.py` 都從這裡取答案。
- `generated_paths(cell_id, root)`：`(root/{cell_id}.pt, root/{cell_id}.json)`。
- `save_generated(cell_id, images, labels, *, metadata, generation, root, extra=None)`：要求 uint8；
  `torch.save({"images", "labels"})`；sidecar JSON 含 `cell_id`、`count`、`per_class`、
  `generation`、`git_commit`、`metadata`（`overwrite=True`）。`extra` 是 Phase 8 加的自由欄位，只進 sidecar：
  `knob`、`conditional`、`paired_across_knob`，以及 `gauss`／`gmm` 取樣器的 `fit` 紀錄。
- `load_generated(cell_id, root)`：`weights_only=True` 載入，`from_uint8` 後包成 `Split`，
  與真實資料同一條路徑。
- `generated_is_stale(cell_id, root)`：sidecar 缺失，或 sidecar 的 `git_commit` 與目前 `git rev-parse HEAD`
  不同。這是 §2.4 第 3 條的第二道防線：只刪 JSON 而留舊影像時，執行器看得出來。

### 8.3 `scripts/sample.py`

肉眼檢查用。旗標：`--checkpoint`（必填）、`--model`（四個擴散模型之一，預設 `ddpm_unet_pixel`）、
`--sampler {ancestral, ddim, euler}`（預設 ancestral）、
`--steps`（預設：ancestral 用 T、其他 50）、`--w`（預設 2.0）、`--out`（預設
`samples/grid_{sampler}{steps}_w{w:.1f}.png`）、`--smoke`。祖先取樣的 `steps` 必須等於 T。
網路由 `registry.build_network(args.model, profile)` 建並 `load_ema_model`，取樣器走 `registry.diffusion_sampler`
（與 `evaluate.py` 同一個派工）；潛空間模型另載自編碼器，樣本經 `wrapper.decode` 解碼回像素。v1.0 時它固定建
`UNet(profile.unet)`、只能取樣像素空間的 U-Net，Phase 8 改成問登錄表。標籤
`arange(10).repeat_interleave(8)`，generator `manual_seed(0)`，`with timed()` 計時，
輸出先 `from_uint8(to_uint8(...))` 再 `save_image_grid(nrow=8)`（每列一個類別），最後印
`clip_stats(samples)`。

---

## 9. 評估（`src/genlab/eval/`、`scripts/evaluate.py`）

### 9.1 `classifier_metrics.py`

- `evaluate_classifier(model, split, batch_size=512)`：`predict` 後回傳 `{"accuracy", "per_class", "confusion"}`。
- `tstr(generated, real_test, *, epochs, lr, batch_size, seed, device, cosine_decay, config)`：
  以 `train_classifier` 在**生成集**上從頭訓練，在真實測試集上 `evaluate_classifier`，再加
  `train_accuracy`（同一個分類器在生成集上的準確率；`train_accuracy − accuracy` 是 F1 的泛化落差面板）。
- `trts(judge, generated, *, max_errors=48)`（`no_grad`）：`predictions = predict(judge, images)`；
  `errors` 是前 48 筆 `[index, 要求的類別, judge 判斷]`（索引順序，供 V11）；
  `confusion = confusion_matrix(predictions, labels)`，**列是要求的類別、行是 judge 的判斷**；
  引數對調會得到轉置。
- `load_judge(config, path, device)`：載入 `payload["model"]`，`eval()`。

### 9.2 `feature_metrics.py`

`feature_stats(features, ridge=1e-6)`：float64；`mu = mean`；`sigma = centeredᵀ·centered / (n − 1)`
（無偏，與 FID 原始定義一致）；`sigma += ridge · I`。ridge 加在**這裡**而不是 `frechet_distance`，
後者對收到的統計量是精確的，測試能拿封閉解逐位元比對。

```python
def _psd_sqrt(matrix):
    eigenvalues, eigenvectors = torch.linalg.eigh(matrix)
    eigenvalues = eigenvalues.clamp_min(0.0)                 # 有限樣本會給 -1e-13
    return (eigenvectors * eigenvalues.sqrt()) @ eigenvectors.T

def frechet_distance(mu1, sigma1, mu2, sigma2):   # 第一個是參考分布（真實）
    mean_term = ((mu1 - mu2) ** 2).sum()
    sqrt1 = _psd_sqrt(sigma1)
    sandwich = sqrt1 @ sigma2 @ sqrt1                        # 與 Σ1Σ2 相似但對稱半正定
    cross = torch.linalg.eigvalsh(sandwich).clamp_min(0.0).sqrt().sum()   # 第二次夾 0
    return mean_term + sigma1.trace() + sigma2.trace() - 2.0 * cross
```

`_pairwise(a, b) = torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")`：
走精確路徑而不是 ‖a‖² + ‖b‖² − 2a·b 的展開。展開式不對稱（同一對點兩次呼叫差 7e-15），
而 PRDC 的半徑取自 real-vs-real 矩陣、球內判定取自 gen-vs-real 矩陣，差一個 ulp 就讓第 k 近鄰
落在自己的球外。

```python
def knn_radius(features, k):                                   # 到第 k 個最近「其他」點的距離
    distances = _pairwise(x, x)
    return distances.topk(k + 1, dim=1, largest=False).values[:, -1]   # 第一個是自己（距離 0）

def prdc(generated, real, k=5):
    radius_real = knn_radius(ref, k); radius_gen = knn_radius(gen, k)
    distances = _pairwise(gen, ref)                            # (N_g, N_r)
    in_real_ball = distances <= radius_real.unsqueeze(0)       # 判定用 ≤
    in_gen_ball = distances <= radius_gen.unsqueeze(1)
    precision = in_real_ball.any(dim=1).mean()                 # 生成樣本落進任一真實球
    recall = in_gen_ball.any(dim=0).mean()                     # 真實樣本落進任一生成球
    density = in_real_ball.sum(dim=1).mean() / k               # 平均落進幾個真實球，除以 k
    coverage = in_real_ball.any(dim=0).mean()                  # 真實球裡至少有一個生成樣本
```

排除自身是規範：包含自身時兩個相同集合的 density 是 1.0 而非 (k+1)/k = 1.2。
`prdc_per_class(gen, gen_labels, real, real_labels, k=5, num_classes=10)`：逐類呼叫 `prdc`，
四個頂層純量是十類的**未加權**平均，另回傳 `k` 與 `per_class`。表格採用 density（保真度）
與 coverage（多樣性）。

### 9.3 `memorization.py`

- `to_unit_scale(images)`：攤平成 (N, D) 並映到 [0, 1]（`add(1).div(2)`）。
- `nearest_neighbour(query, reference, *, chunk_size=512)`：兩段式。先用 float32 的展開式
  `d² = ‖r‖² − 2·q·rᵀ + ‖q‖²` 取 `argmin`（只需索引），再對選中的配對在 float64 下直接相減
  精算距離（展開式對相近的點會相消，訓練影像查自己會回報 1e-2 而不是 0）。分塊是必要的，
  10,000 × 60,000 的 float32 矩陣是 2.4 GB。
- `distance_histogram(distances, bins, hist_max)`：`index = floor(d / hist_max · bins).clamp(0, bins − 1)`，
  `bincount`；超過上界落入最後一箱。64 箱、0 到 8，邊界固定不再更動。
- `calibrate(test_images, train_images, *, percentile, split_fraction, seed, bins, hist_max)`：
  以 `memorization|split` 的種子 `randperm` 測試集，前 `round(N · 0.5)` 張校準、其餘量測；
  `tau = quantile(cal_dist, 0.01)`；`null_rate = mean(meas_dist < tau)`；另回傳 `null_hist`、
  `calibration_count`、`measurement_count`。同一批影像既校準又量測的話 null 依定義恰好 1%，
  半分後「大約 1%」才可證偽（二項 1σ = 0.14 pp）。
- `memorization_report(generated_images, train_images, *, tau, bins, hist_max, n_nearest=0)`：
  `mem_rate = mean(d < tau)`、`min_dist`、`median_dist`、`hist`；`n_nearest > 0` 時附
  `nearest = [[gen_index, train_index, distance], ...]`（`topk(largest=False)`）。

`mem_rate` 會被 guidance 混淆（w 大時樣本往類別典型樣貌收斂，那裡本來就是訓練集最密處），
表格稱它 train-set proximity rate。

### 9.4 `efficiency.py`

- `parameter_count(model) = sum(p.numel() for p in model.parameters())`。
- `count_gflops(forward)`：`FlopCounterMode(display=False)` 下跑一次 `forward()`，
  `get_total_flops() / 1e9`。乘加各算一次，`Linear(in, out)` 在 batch 1 是 `2·in·out`（測試基準）。
- `forward_gflops(model, shape)`：在模型所在裝置建 `zeros(1, *shape)`、`t = zeros(1, int64)`、
  `y = zeros(1, int64)`，batch 1，得到每張影像的成本，可直接乘 NFE。
- `efficiency_report(*, params, gflops_forward, nfe, train_seconds, gen_seconds, gen_seconds_per_image, params_ae=None, params_decoder=None, gflops_decoder=None, ae_train_seconds=None)`：
  軸向 C 專用的四欄在其他軸向是 None 而非 0。

### 9.5 `report.py`

`CELL_KEYS`（§4.8 的頂層鍵，測試直接比對）：`cell_id`、`model`、`axis`、`sampler`、`steps`、`w`、`knob`、`knob_value`、
`train_seed`、`valid`、`metadata`、`generation`、`tstr`、`trts`、`features`、`memorization`、`efficiency`，共 17 個
（`knob` 與 `knob_value` 是 Phase 8 加的，第 16.5 節）。

- `feature_metrics(judge, generated, real_test, profile, *, labels=None, labels_source="conditioning")`：`embed` 兩個集合，`feature_stats`
  各自加 ridge，`fd = frechet_distance(mu_real, sigma_real, mu_gen, sigma_gen)`（真實測試集是參考），
  `prdc = prdc_per_class(..., k=5)`。
- `memorization_metrics(cell, generated, real_train, real_test, profile)`：**就地**呼叫 `calibrate`
  （0.2 秒，讓 `evaluate.py` 不依賴 `reference.py --sanity`；同函式同種子，數值必然一致），
  `n_nearest = 16 if cell.is_main(cfg) and cell.train_seed == 0 else 0`：旋鈕在主值、種子 0 的格位才記
  （v1.0 的條件是 `cell.w == w_main`，全矩陣 11 格；Phase 8 起含 τ、ψ 的主值，MNIST 主矩陣是 18 格）。
- `build_cell_report(cell, *, generation, tstr_block, trts_block, features, memorization, efficiency, metadata)`：
  `metadata = {**metadata, "end_timestamp": utc_timestamp()}`（在組裝那一刻重蓋；呼叫端的
  `metadata_block` 是在引數裡建好的，Python 先算引數再呼叫，那個時間戳落在評估之前）；
  `valid = generation["nonfinite_count"] == 0`。
- `evaluate_generated_set(cell, generated, *, generation, judge, real_train, real_test, profile, efficiency, metadata)`：
  先把 `generated` 搬到 judge 的裝置一次；順序 `tstr`（種子 `cell.tstr_seed`）→ `trts` →
  `feature_metrics`（`no_grad`）→ `memorization_metrics` → `build_cell_report`。

### 9.6 `scripts/evaluate.py`

旗標：`--cell {cell_id}`（必填）、`--ablation`（消融格位，寫到 `results/phase8/ablation/cells/`；格位不在對應的矩陣裡就
`SystemExit`，主矩陣的格位不能加、消融的格位不能不加）、`--smoke`。流程（下面保留 v1.0 的寫法；Phase 8 起模型、自編碼器與取樣器
都由登錄表給，第 16.1 節）：

1. `cell = parse_cell_id(args.cell)`；`schedule = NoiseSchedule(profile.schedule, device)`。
2. checkpoint `checkpoints/{prefix}{model}_s{seed}.pt`（smoke 前綴 `smoke_`）。軸向 C 另載
   `{prefix}ae_s0.pt` 成 `wrapper`，U-Net 設定改成 `in = out = z_channels`。
3. 網路：v1.0 是 `DiT(profile.dit)` 或 `UNet(...)` 加 `load_ema_model`；現在第 2、3 步合成一行
   `registry.load_trained(cell.model, cell.train_seed, profile, device, smoke)`，一次載入模型與（軸向 C、C-link 的）自編碼器。
4. `build_sampler(cell, model, schedule)` 把三個取樣器包成 `SamplerFn`：

   - `ancestral`：先檢查 `cell.steps == schedule.num_timesteps`，否則 `ValueError`。
   - `ddim`：`steps=cell.steps`。
   - `euler`：`steps=cell.steps`，不用 `schedule`。

   `steps` 一定要從 cell 傳進來，否則 `ddim{10,20,50,100}` 四格會變成同一個設定而四份結果都看起來正常。
5. `ensure_generated`：`generated/{cell_id}.pt` 與 sidecar 都在且不過期就沿用（回傳
   `load_generated` 與 sidecar 的 `generation`），否則以 `generate_set(..., sample_shape=wrapper.latent_shape 或像素的影像形狀（MNIST 是 (1, 28, 28)）, to_pixels=wrapper.decode 或 None, n_per_class=1000, batch_size=250, gen_seed=cell.gen_seed, w=cell.w)`
   重生，`save_generated` 後再 `load_generated` 讀回（走同一條 uint8 路徑）。
6. `judge = load_judge(profile.classifier, checkpoints/judge.pt, device)`（judge 路徑不加 smoke 前綴）；
   載入真實 train 與 test。
7. `train_seconds` 讀自 `results/train/{model}_s{seed}.json` 的 `total_seconds`（缺則 None）。
8. 軸向 C 額外欄位：`params_ae`、`params_decoder`、`gflops_decoder`（對 `zeros(1, *latent_shape)` 計）、
   `ae_train_seconds`（讀 `results/train/ae_s0.json`）。解碼器每張影像只跑一次，不乘 NFE。
9. 擴散前向的 FLOPs 在它實際跑的形狀上量（潛空間是 `wrapper.latent_shape`，像素是影像形狀）；現在由
   `registry.probe_gflops(loaded, device)` 給，一次前向的模型量的是取樣網路（VAE 的解碼器、生成器、自編碼器的解碼器）。
10. `efficiency_report(...)`，`evaluate_generated_set(...)`，印摘要。
11. smoke 不寫；否則 `write_json(results/cells/{cell_id}.json, report)`，**預設 `overwrite=False`**，
    檔案已存在就 `FileExistsError`。

---

## 10. 參考值（`scripts/reference.py`、`scripts/model_report.py`）

`reference.py` 旗標：`--judge`、`--ceiling`、`--sanity`、`--floors`、`--all`、`--smoke`；Phase 8 加 `--binarise`、`--probe-null`、
`--blur`，Phase 9 加 `--robust-spaces`（第 16.6 節）。
`--all` 的實際執行順序是 **judge → ceiling → floors → sanity → binarise → probe_null → blur**（`main()` 裡逐旗標分派的順序；
`--robust-spaces` 不在 `--all` 裡），遇到第一個非零退出碼就停。`--ceiling` 與 `--sanity` 需要 `checkpoints/judge.pt`；v1.0 的四個模式裡
`--floors` 是唯一不需要 judge 的。smoke 模式下各個模式都不寫 JSON。所有參考 JSON 以 `overwrite=True` 寫。

### 10.1 `--judge`

見第 7.5 節。

### 10.2 `--ceiling` → `results/reference/real_ceiling.json`

對 `index in (0, 1, 2)`：`per_class_subset(train, 1000, seed=real_ceiling_subset_seed(index))`，
用**同一套** `tstr`（種子 `real_ceiling_tstr_seed(index)`）在真實子集上訓練、真實測試集評估；
記每次的 `index`、`accuracy` 與 `seconds`；`accuracy_mean` 與樣本標準差 `accuracy_std`
（除以 n − 1）。另算 `real_vs_real`：`per_class_subset(train, 1000, seed=real_ceiling_subset_seed(0))`
對完整測試集的 FD 與 `prdc_per_class`，10,000 對 10,000，與格位同規模，是 §4.7 第 3 項指定的
有限樣本地板與 F8 的 n = 10,000 點。鍵：`kind`、`accuracy_mean`、`accuracy_std`、`runs`、
`judge_test_accuracy`、`judge_test_per_class`、`real_vs_real`、`metadata`。

### 10.3 `--sanity` → `results/reference/metric_sanity.json`

每個指標跑在答案已知的輸入上：

- `fd_real_vs_real_halves`：以 `sanity|halves` 的種子把測試集 `randperm` 切成兩半，兩半特徵的 FD（應該小）。
- `fd_noise_vs_real`：`rand(N, 1, 28, 28) · 2 − 1` 的均勻雜訊（種子 `sanity|noise`）對真實測試集（應該大）。
- `prdc_real_vs_real`：同兩半的 `prdc_per_class`（應該接近 1）。
- `tau`、`null_rate`、`null_hist`、`calibration_count`、`measurement_count`：`calibrate(...)`，
  與 `report.memorization_metrics` 同函式同種子。
- `fd_floor`：對 n ∈ {500, 1000, 2000, 5000}（`2n > 測試集大小` 者跳過），各三次以
  `fd_floor|n{n}|d{draw}` 的種子取 `randperm[:2n]`，前 n 對後 n 的 FD；記 `mean` 與 `draws`。
  量的是 FD 隨 n 的系統性正偏差。

### 10.4 `--floors` → `results/reference/loss_floors.json`

三個訓練目標的內容盲地板（F6 的虛線）。定義（`FLOOR_DEFINITION`）：只知道每個座標邊際均值與
變異數、且對 x_t 線性的最佳預測器的 MSE，對座標與 t 取平均。

```python
def eps_floor(variance, alphas_cumprod):
    # x_t = √ᾱ x_0 + √(1−ᾱ) ε ⇒ Var(x_t) = ᾱσ² + (1−ᾱ)，Cov(ε, x_t) = √(1−ᾱ)
    # Var(ε) − Cov²/Var(x_t) = ᾱσ² / (ᾱσ² + 1 − ᾱ)
    block = a * flat / (a * flat + (1.0 - a))          # 分塊累加，float64

def velocity_floor(variance, grid):
    # x_t = (1−t) x_0 + t x_1，u = x_1 − x_0
    # Var(u) = σ²+1，Var(x_t) = (1−t)² + t²σ²，Cov(u, x_t) = tσ² − (1−t)
    var_xt = (1.0 - t) ** 2 + t**2 * flat
    cov = t * flat - (1.0 - t)
    block = (flat + 1.0) - cov**2 / var_xt.clamp_min(1e-300)
```

σ² = 0 的座標（常數背景）ε 地板恰為 0；σ² = 1 時 velocity 的逐 t 形式是 1 / (2t² − 2t + 1)，
在 [0, 1] 上積分恰為 π/2（`tests/test_floors.py` 的驗算）。常數：`CONSTANT_VARIANCE = 1e-4`
（低於此的座標算常數，得 `constant_fraction`）、`VELOCITY_GRID = 10_000`（[0, 1) 的左端點）、
`FLOOR_CHUNK = 500`。座標變異數用 `var(dim=0, unbiased=False)`。`eps_latent` 需要 `ae_s0.pt`：
以 `reference|floors` 的種子對訓練集分塊 `wrapper.encode(sample=True)`（後驗樣本）取統計；
缺檔時記 `null` 並提示 ae 階段之後再跑一次，`reproduce.sh` 就是這樣安排的。鍵：`kind`、
`definition`、`mean_alpha_bar`、`constant_variance_threshold`、`t_grid`、`eps_pixel`、`eps_latent`、
`velocity_pixel`、`metadata`；每個地板子字典有 `floor`、`per_coordinate_variance_mean`、`constant_fraction`
（latent 另有 `scale_factor`）。

### 10.5 `scripts/model_report.py`

旗標：`--model`（必填）、`--match-unet`、`--smoke`。`build_model` 依模型名建網路與輸入形狀
（`ddpm_unet_latent` 用 `in = out = z_channels`、形狀 (4, 7, 7)；其餘 (1, 28, 28)）；量 `params` 與
`forward_gflops`。只有 `ddpm_unet_pixel`（→ `unet_params.json`）與 `ddpm_dit_pixel`
（→ `dit_matching.json`）會寫檔，其他模型只印不寫（§8 不產生計畫沒要的檔案）。

`match_dit(profile, target)`：`DIT_DEPTH_CANDIDATES = range(6, 16)`，d、heads、p 固定，對每個
depth 建 `DiT` 算 `params`、`deviation = (params − target) / target`、
`within_tolerance = |deviation| ≤ 0.10`、`gflops_forward`；`chosen` 是容差內偏差最小者，
沒有則回傳 1 並依 §5 提示改 d。只掃 depth 是刻意的：軸向 D 問的是「換骨幹」，不是「換一個調過的骨幹」。
`target` 讀自 `results/reference/unet_params.json` 的 `params`，是實測值而不是計畫的估計。

---

## 11. 矩陣與編排

### 11.1 `matrix.py`

常數：`MODELS`、`SAMPLERS`（v1.0 是三個擴散取樣器 `("ancestral", "ddim", "euler")`；現在這三個叫 `DIFFUSION_SAMPLERS`，
`SAMPLERS` 另含一次前向的 `prior`、`gauss`、`gmm`、`direct`，共七個）、`TRAIN_SEEDS = (0, 1, 2)`、
`AXIS_BY_MODEL_SAMPLER`（下表是 v1.0 的五列；Phase 8 加了 E、F、F0、C-link 的八項，Phase 11 加了潛空間與 DiT 配 `ddim` 的兩項，
共十五項，見第 16.5、17.4 節）：

| (model, sampler) | axis |
|---|---|
| (`ddpm_unet_pixel`, `ancestral`) | baseline |
| (`ddpm_unet_pixel`, `ddim`) | A |
| (`fm_unet_pixel`, `euler`) | B |
| (`ddpm_unet_latent`, `ancestral`) | C |
| (`ddpm_dit_pixel`, `ancestral`) | D |

cell id 文法在 v1.0 是 `{model}-{sampler}{steps}-w{w:.1f}-s{train_seed}`；Phase 8 推廣成
`{model}-{sampler}{steps}-{knob}{value}-s{train_seed}`（第 16.5 節），正規表達式是
`^(?P<model>[a-z][a-z0-9_]*)-(?P<sampler>[a-z]+)(?P<steps>\d+)-(?P<knob>w|tau|psi)(?P<value>[\d.]+|inf)-s(?P<seed>\d+)$`。
`format_w` 現在是 `format_knob_value` 的別名：值印成最短的無損小數，一位不夠才用兩位（2.25 印成 "2.25"），正無限大印成 `inf`；
兩位也表示不了的值才 `ValueError`（2.125 會變成 "2.12"，在永不覆寫下被靜默跳過）。`make_cell_id`、`parse_cell_id` 互為反函式。

`Cell(model, sampler, steps, w, train_seed)` 的屬性：`cell_id`、`axis`、`gen_seed`、`tstr_seed`、
`nfe = steps × (2 if w != 1.0 else 1)`。Phase 8 起 `Cell` 另有 `knob`、`value`、`is_main(cfg)` 與建構用的 `Cell.of(...)`，
一次前向的取樣器 NFE 是 1（第 16.5 節）。

v1.0 的 `build_matrix(evaluation)` 是七個家族，順序固定（現在這七族在 `build_main_matrix` 的開頭；`build_matrix` 依工作目錄的
標記分派到 MNIST、先導、研究或主資料集的矩陣，第 17.4、18.3、19.4 節）：

```python
extra_steps = tuple(s for s in step_grid if s != 50)          # (10, 20, 100)
families = [
    ("ddpm_unet_pixel",  "ancestral", (1000,),      w_grid),   # 6 w × 3 seed = 18
    ("ddpm_unet_pixel",  "ddim",      (50,),        w_grid),   # 18
    ("ddpm_unet_pixel",  "ddim",      extra_steps,  (w_main,)),# 3 × 3 = 9
    ("fm_unet_pixel",    "euler",     (50,),        w_grid),   # 18
    ("fm_unet_pixel",    "euler",     extra_steps,  (w_main,)),# 9
    ("ddpm_unet_latent", "ancestral", (1000,),      w_grid),   # 18
    ("ddpm_dit_pixel",   "ancestral", (1000,),      w_grid),   # 18
]
for model, sampler, step_values, w_values in families:
    for steps in step_values: for w in w_values: for train_seed in TRAIN_SEEDS: ...
```

合計 108 格；Phase 8 的五族與 Phase 9 的 C-link 種子接在後面，主矩陣共 153 格（第 16.5 節）。

### 11.2 `scripts/run_matrix.py`

不算任何指標，只決定哪些格位要跑並把每一格交給 `scripts/evaluate.py` 的**子行程**：
完成的判準是 `results/cells/{id}.json` 存在（檔案系統的事實，可續跑）、每格一個乾淨的行程
（CUDA 碎片與全域狀態不累積）、每格的 stdout 是它自己的紀錄。沒有覆寫模式。

`status(cell, smoke)`：`done`（JSON 存在）、`valid`（JSON 可讀且 `valid` 為真；讀不動算無效）、
`checkpoint`、`generated`（`.pt` 存在）、`stale`（`generated_is_stale`）。
`is_missing(row) = not done or valid is False`：`valid: false` 算缺口，因為 `aggregate.py`
會排除它。`--filter GLOB` 用 `fnmatch` 對 cell id 篩選。`families` 依 (model, sampler) 分組
（v1.0 的矩陣是五組，MNIST 的主矩陣現在是 12 組）。

四種互斥模式：

- `--list`：每格一列（axis、NFE、JSON 有效／無效／無、生成集 過期／有／無、權重 有／無），最後印總數與待處理數。
- `--missing`：每個缺口一列 `cell_id\t理由`（無效／缺權重／未評估）；矩陣完整時什麼都不印。
  這是唯一不印設定前言的模式。
- `--dry-run`（§2.4 第 2 條的成本閘門）：印狀態摘要與缺的 checkpoint；每個家族取 NFE 最高的格位
  為代表，`time_one_batch` 在協定的 `generation_batch` 上跑**一批**（自行重建模型並載 EMA，
  CUDA 同步計時），得每張影像每 NFE 的秒數；以 `rate × 10,000 × nfe` 外推各家族待跑格位的
  GPU 小時，評估的秒數取已完成格位的中位數（`measured_evaluation_seconds`；正值的紀錄少於 5 份才用每格 40 秒），
  印總計並提醒要寫進 CHANGELOG、另取成本許可才能 `--run`。
- `--run`：待跑格位分成 `ready`（有 checkpoint）與 `blocked`（缺，印出並跳過）；對每一格
  `subprocess.run([sys.executable, str(EVALUATE), "--cell", cell_id, *flags], check=False)`（`EVALUATE` 是 `evaluate.py`
  的絕對路徑，`--ablation` 時 `flags` 帶 `--ablation`）；
  非零退出碼記進 `failures` 但**不中止整批**，最後統一列出並以非零退出。

### 11.3 `scripts/reproduce.sh`

`set -euo pipefail`、`cd` 到倉庫根、`export PYTHONUTF8=1`（Windows 上 Python 被導向管線時預設
用 ANSI 代碼頁）。旗標 `--dry-run`（只列指令與估時）、`--from STAGE`（從某階段接到最後）、`--dataset`（Phase 11 起：CIFAR-10 的
三個執行目錄，各七個階段，第 17.5、18.7、19.5 節）。
`run()` 印 `+ 指令`，非 dry-run 才執行；任何一步非零就停在那裡。v1.0 的七個階段（Phase 8、9、10 另加四個，共十一個，見第 16.10 節）：

1. `env`：`env_check.py`。
2. `reference`：`reference.py --judge` → `model_report.py --model ddpm_unet_pixel` →
   `model_report.py --model ddpm_dit_pixel --match-unet` → `reference.py --ceiling` →
   `reference.py --sanity` → `reference.py --floors`。Phase 8 起這個階段另跑 `--binarise`（只在 MNIST）、`--probe-null` 與 `--blur`。
3. `ae`：`train_ae.py --train-seed 0`，再跑一次 `reference.py --floors`（`eps_latent` 要有 `ae_s0.pt`）。
4. `train`：4 模型 × 3 種子；最終 checkpoint 與訓練摘要都在就跳過，只有 `_last.pt` 就 `--resume`，否則從頭。
5. `matrix`：`run_matrix.py --run`。
6. `figures`：`figures.py`。
7. `aggregate`：`aggregate.py`。

估時只讀 `results/` 與 `figures/` 裡已記錄的秒數，沒有紀錄就說沒有。fresh clone 裡
`results/cells/` 是版控的，主矩陣（Phase 9 後 153 格）與消融（72 格）會全部被跳過；要從零重現得先在一個說明理由的 commit
裡刪掉 `results/cells/` 與 `generated/`。

---

## 12. 表與圖

### 12.1 `scripts/aggregate.py`

只讀 `results/cells/*.json`、`results/reference/*.json`、`results/train/*.json` 與
`figures/figures_log.json`；從不載入 checkpoint 或生成集。輸出：

- `results/tables/all_cells.csv`：每格一列，含無效格位（有 `valid` 欄），32 欄（v1.0 是 30 欄，Phase 8 加 `knob` 與 `knob_value`）由 `CELL_COLUMNS`
  的 (標題, 點分路徑) 定義，`dig(cell, "a.b.c")` 取值。
- `results/tables/main_table.md` 與 `.csv`：五個主設定（baseline、A: ddim50、B: euler50、C: latent、
  D: DiT）在 `w_main` 的有效格位，對三個訓練種子取 mean ± std（樣本標準差；只有一個種子時不顯示 ±）。
  指標欄 TSTR、TRTS、FD、density、coverage、mem_rate；單值欄（取該組第一格）params、GFLOPs/張、
  NFE、訓練秒數、生成秒數。`per_image_gflops = gflops_forward × nfe + (gflops_decoder or 0)`，
  解碼器不乘 NFE。CSV 把 mean 與 std 分成兩欄，欄名是 §4.8 的識別字（`CSV_KEYS`）。
  `.md` 與 README 的區塊由同一個 `main_table_body()` 產生。
- README 的兩個標記區塊 `<!-- aggregate:main-table -->` 與 `<!-- aggregate:measured-time -->`
  之間的內容（`write_readme_blocks`；smoke 不碰 README）。
- F1 到 F8 的 PNG（`_save` 以 dpi 160 存），紀錄合併進 `figures/figures_log.json` 的對應 id（不動 V 條目）。
- `figures/index.html` 與 `figures/portable.html`（後者把每張 PNG 內嵌成 base64 data URI，
  不入版控）。兩者都宣告 mobile viewport、無外部資源、無 JavaScript。
- stdout：`slow_epoch_warnings()`，某次訓練最慢的 epoch 超過中位數 1.3 倍時印一行。

F 系列各圖讀什麼（`valid_cells()` 先排除 `valid: false`）：

| id | 檔名 | 內容與來源 |
|---|---|---|
| F1 | `guidance_sweep.png` | 六面板對 w：TSTR、TRTS、FD、density、coverage、泛化落差 `train_accuracy − accuracy`；五個主設定；誤差棒是種子 std；參考線來自 `real_ceiling.json` |
| F2 | `steps.png` | 對步數（log x）：TSTR、FD、每張生成秒數；ddim（基準權重）與 euler（FM 權重）家族在 w_main，對種子取 mean ± std |
| F3 | `quality_vs_compute.png` | TSTR 與 FD 對每張 GFLOPs（log x），每個 (model, sampler, steps) 一點，標記依模型 |
| F4 | `confusion.png` | 五個主設定的 TSTR 與 TRTS 混淆矩陣（種子 0） |
| F5 | `per_class.png` | 逐類 TSTR/TRTS 長條；judge 逐類與天花板逐類（三次平均）為標記 |
| F6 | `loss_curves.png` | 四面板 `loss_curve`，各自的地板虛線由 `F6_FLOOR_KEY` 對到 `loss_floors.json`（基準與 DiT 共用 `eps_pixel`） |
| F7 | `memorization_hist.png` | 五個主設定（種子 0）的 `memorization.hist` 疊在 `metric_sanity.json` 的 `null_hist` 上 |
| F8 | `fd_floor.png` | `fd_floor` 對 n，加 `real_ceiling.json` 的 `real_vs_real` 在 n = 10,000 的點 |

### 12.2 `scripts/figures.py`

只畫圖、不算指標；可讀 `results/cells/` 取索引與格位清單。每張圖的噪音種子是
`derive_seed(f"figure|{figure_id}")`；ε 模型的視覺化取樣器是 DDIM-50、Flow 是 Euler-50
（`profile.figures.vis_steps`），除非那張圖在講取樣器本身。caption 是繁體中文，寫進
`figures_log.json` 與 `index.html`，不燒進 PNG（matplotlib 預設字型沒有 CJK 字符）。
`PROTOCOL_CELLS` 定義每個模型的協定 (sampler, steps)；`is_protocol_cell` 另要求 `w == w_main`、`train_seed == 0`。

`REGISTRY`（id → producer, 需要的輸入）：

| id | 內容 | 需要 |
|---|---|---|
| V1 | 主格位 10 類 × 8 張，取自**儲存的生成集**（不重新取樣） | `generated/` 的主格位 |
| V2 | 每個已評估格位的 10 × 6 縮圖 | `generated/` 的每格 |
| V3 | 真實測試影像與各模型主格位並排 | `generated/` 與真實測試集 |
| V4 | 固定 x_T × w ∈ {0, 1, 1.5, 2, 3, 5, 8}，每模型一張 | 各 checkpoint |
| V5 | 同一 x_T 在四個步數：DDIM（基準）與 Euler（FM）兩塊 | 兩個 s0 checkpoint |
| V6 | 去噪軌跡，11 個快照；Flow 用 `V6_FLOW_STEPS = 100` 讓 t = 0, 0.1, …, 1 落在整數步 | 各 checkpoint |
| V7 | 四個模型共用一批噪音（潛空間另抽同種子的不同形狀） | 四個 checkpoint |
| V8 | 自編碼器重建、絕對誤差、四個潛碼通道 | `ae_s0.pt` |
| V9 | 訓練途中快照，合併 `training.py` 寫的 PNG（那些 EMA 權重已不存在，無法重取樣），取最小的有快照的種子 | `samples/` |
| V10 | 兩個端點的球面內插（slerp）八欄，DDIM 塊與 Euler 塊同端點 | 兩個 checkpoint |
| V11 | judge 判錯的影像，標「要求 → 判斷」；沒有錯誤時畫一張說明圖而不是省略檔案 | `trts.errors` 與生成集 |
| V12 | 每個 w_main、種子 0 格位的 16 對最近 (生成, 訓練) | `memorization.nearest` 與生成集 |

`--only ID` 只重畫一張並只更新 `figures_log.json` 的該 id；每條紀錄帶 `seed_key`、`seed`、
`seconds`、`profile`、`git_commit`、`requires`，`generated_at` 記在 log 的頂層。

---

## 13. 測試（`tests/`）

`uv run pytest` 跑全部；`-m "not smoke"` 略過端到端冒煙。全部在 CPU、不下載資料。現在共 55 個測試檔：
第 13.2 節先列 v1.0 的 27 個，再列 Phase 8 之後加的 28 個。

### 13.1 `conftest.py`

- `load_script(name)`：把 `scripts/{name}.py` 以 `importlib` 載成模組（`scripts/` 不在套件裡，
  而 `build_sampler` 的派工只住在那裡）。
- `pytest_configure`：stdout/stderr 改 UTF-8。
- 合成 fixture `FakeMNIST(images, labels)`：`_make_split(n_per_class, seed)` 用固定的
  `_TEMPLATE_SEED = 20260907` 生成十個類別模板（**兩個切分共用**，否則 train 學到的東西在 test
  上毫無關係），再加 `0.3 × noise` 後 clamp；`fake_train` 每類 32 張（種子 0）、`fake_test` 每類 16 張（種子 1）。

### 13.2 各測試檔驗什麼

| 檔案 | 主題 |
|---|---|
| `test_seeds.py` | `derive_seed` 決定性、不同鍵不同值、落在 numpy 的範圍內；天花板三個索引的種子互異；`gen_seed` 不依 steps 與 w；`tstr_seed` 逐格不同 |
| `test_utils.py` | `metadata_block` 有 §4.8 全部的鍵且拒絕未知種子欄位、`write_json` 拒絕覆寫、排程端點隨 T 縮放、smoke profile 小但不退化、分類器只 pool 兩次 |
| `test_data.py` | 值域與形狀、子集平衡與決定性、uint8 往返（其中四條需要已下載的 MNIST，缺檔時略過） |
| `test_matrix.py` | 153 格（前 108 與前 147 個 id 逐字凍結）、id 唯一、每個 id 解析得回去、`format_w` 接受 2.25 而拒絕兩位小數表示不了的 2.125 |
| `test_unet.py` | 正弦嵌入的形狀、接受 float、能分辨相鄰時間步；類別嵌入有 null token；標籤丟棄逐樣本且命中機率；條件是時間與類別的和；注意力等於樸素逐頭迴圈且初始化為恆等；`Upsample` 能對齊奇數尺寸；(B, 1, 28, 28) 與 (B, 4, 7, 7) 的輸出形狀；初始化輸出為 0；skip 全部消耗；參數量在預期範圍 |
| `test_dit.py` | `unpatchify(patchify(x)) == x` 且列優先；位置嵌入每 patch 一列、維度須為 4 的倍數、是 buffer 不是參數；每個 block 初始化恆等、整個網路輸出恰為 0、只歸零 gate 不夠；`modulate` 在 0 時恆等；LayerNorm 無 affine；depth 與參數量線性；注意力對照、跨 token 混合、拒絕不可整除的頭數 |
| `test_autoencoder.py` | 編解碼形狀、KL 在 μ = 0、log σ² = 0 時為 0 且與手算相符 |
| `test_classifier.py` | 特徵維度、`confusion_matrix` 的方向、`train_classifier` 決定性 |
| `test_diffusion.py` | ᾱ 嚴格遞減且 ᾱ_0 = 1 − β_0、後驗變異數非負、`q_sample` 在 t ∈ {0, T−1} 的閉式、guidance 在 w = 1／0／3 的三個等式、`drop_labels` 的機率 |
| `test_ddim.py` | 子序列的首尾與去重、η = 1 時係數等於 DDPM（σ = √β̃_t、均值相同）、η = 0 決定性 |
| `test_flow.py` | 常數速度的 stand-in 模型下 Euler 在 N ∈ {1, 10, 50} 以 float64 回到 x1（1e-6）、NFE、真速度下損失為 0、時間輸入是 float 且乘了 1000 |
| `test_latent.py` | encode(mean) → unscale → decode 等於自編碼器自己的均值重建、(B, 4, 7, 7) 前向、`LatentWrapper` 不在參數裡 |
| `test_training.py` | 同種子兩次訓練逐位元相同、中斷後續跑步數相同且軌跡相同、EMA 一步等於 `d·old + (1−d)·new`、`loss_curve` 點數、快照鉤子還原 RNG（含回呼拋例外時）且不改變軌跡 |
| `test_generate.py` | 生成集往返、同 `gen_seed` 逐位元相同、`clip_fraction`／`max_abs`／`nonfinite_count` 的已知答案、`generated_is_stale` |
| `test_tstr_trts.py` | 真實 1000/類的複本 TSTR 接近天花板、打亂標籤接近 10%；TRTS 同理；`errors` 上限 48 |
| `test_feature_metrics.py` | 相同統計量 FD = 0、對角 Σ 的閉式、相同集合 PRDC = 1 且 density = 1.2、縮小集合 precision 升 coverage 降、平移集合 precision 降 |
| `test_memorization.py` | `to_unit_scale` 的映射、完全複製的距離恰為 0、與暴力法一致、分塊不改結果、直方圖總和等於樣本數且溢出落最後一箱、校準半與量測半不重疊、複製訓練集全部被標記、無關集合不被標記、`nearest` 只在要求時記錄、區塊有 §4.8 全部的欄位 |
| `test_efficiency.py` | `Linear(in, out)` 在 batch 1 報 `2·in·out`、`efficiency_report` 的鍵 |
| `test_report.py` | cell JSON 有 `CELL_KEYS`、注入 NaN 後 `valid = false`、`end_timestamp` 在組裝時重蓋 |
| `test_evaluate.py` | `build_sampler` 的派工、祖先取樣步數不等於 T 時拒絕、smoke 目錄 |
| `test_run_matrix.py` | 什麼算完成（含讀不動的 JSON）、`valid: false` 算缺口、絕不覆寫（已完成的格位不生子行程）、`--filter` |
| `test_floors.py` | `eps_floor` 在 σ² = 1 等於 mean ᾱ、σ² = 0 為 0、對座標平均而非對變異數平均；`velocity_floor` 在 σ² = 1 為 π/2、σ² = 0 為 0、逐 t 閉式、對路徑端點不對稱；`constant_fraction` 的門檻 |
| `test_figures.py` | 每張 V／F 圖的檔案存在、`index.html` 的每個 `src`／`href` 可達且無外部資源、`portable.html` 全內嵌、viewport meta、聚合函數對假種子的平均與 std |
| `test_aggregate_final.py` | `main_table.csv` 欄名、README 的主表區塊與 `main_table.md` 逐字相同、慢 epoch 警告的門檻 |
| `test_cli.py` | 每支腳本 `--help` 建得起來 |
| `test_reproduce.py` | `reproduce.sh --dry-run` 依序列出十一個階段、未知階段退出 2；`--dataset` 的三個 CIFAR-10 目錄各列出七個階段與各自的訓練清單 |
| `test_smoke.py` | 見下 |

Phase 8 之後加的測試檔（各檔的檔頭有更完整的說明）：

| 檔案 | 主題 |
|---|---|
| `test_registry.py` | 模型登錄表（Phase 8） |
| `test_samplers.py` | 一次前向的取樣器：截斷常態的反 CDF、跨旋鈕值的配對、值域轉換 |
| `test_density.py` | 事後密度估計：逐類全共變異高斯與對角 GMM 的 EM |
| `test_vae.py` | 設定 E 的 VAE：網路的形狀、continuous Bernoulli、KL、ELBO、IWAE |
| `test_gan.py` | 設定 F 與 F0 的網路、損失、正則與排程 |
| `test_training_gan.py` | GAN 的訓練迴圈：冒煙、含 dropout 的續跑、探針與快照不動軌跡、standing statistics |
| `test_probe_null.py` | 閘門 G-F(iii) 的漂移統計量、GAN 探針的 null 分布與 `train_gan.py --gate` |
| `test_blur_reference.py` | `reference.py --blur` 的高斯模糊 |
| `test_ablation_matrix.py` | Phase 8 的消融矩陣與變體表 |
| `test_feature_spaces.py` | Phase 9 的穩健性特徵空間 |
| `test_robust_reference.py` | `reference.py` 的 Phase 9 參考列 |
| `test_rescore.py` | `scripts/rescore.py` |
| `test_robustness_table.py` | `aggregate.py` 的穩健性表 |
| `test_single_sources.py` | 同一條規則只寫在一個地方（Phase 9 任務 7） |
| `test_smoke_outputs.py` | 冒煙模式不碰追蹤中的正式輸出 |
| `test_f_series.py` | `aggregate.py` 的 F1–F5、F7、F8 產生器 |
| `test_index_sections.py` | 檢視頁的主表、格位瀏覽器與無效格位清單 |
| `test_train_cost.py` | `scripts/train_cost.py`（Phase 10） |
| `test_train_cost_table.py` | `aggregate.py` 的訓練成本表與 epoch 警告 |
| `test_dataset_binding.py` | 資料集綁定：工作目錄的標記檔決定資料集，倉庫根目錄仍是 MNIST |
| `test_cifar10_shapes.py` | CIFAR-10 的形狀：每個網路在 3×32×32 上前向，MNIST 的規模一個參數都不變 |
| `test_pilot_configuration.py` | Phase 11 的先導設定：先導矩陣、profile、預算探針 |
| `test_pilot_outputs.py` | Phase 11 的先導輸出：先導表、先導的檢視頁、V2 限定、重現腳本的資料集參數 |
| `test_phase12_study.py` 到 `test_phase16_grids.py`（五個） | 各期的設定、矩陣與主表（第 18 到 22 節） |

### 13.3 `test_smoke.py` 的七條端到端

全部用 `smoke_profile()`、CPU、把 `training.CHECKPOINT_DIR` 指到暫存目錄：

1. 基準 DDPM：斷言 smoke 排程真的到雜訊（`sqrt_alphas_cumprod[-1] < 0.01`）；`training.train`；
   `load_ema_model` 後模型在 eval；透過 `load_script("evaluate").build_sampler` 建取樣器；
   生成集的形狀、dtype、有限性；存讀往返；訓練 smoke judge；TSTR；再生成一批 DDIM 並斷言
   它比祖先取樣快；`evaluate_generated_set` 的鍵等於 `CELL_KEYS`、`valid`、`axis == "A"`、
   FD 有限且非負（100 個樣本在 256 維，共變異降秩）、PRDC 在 [0, 1 + 1/k]、直方圖總和、
   `nearest` 恰 16 筆、`nfe`。
2. 潛空間：訓練自編碼器、包裝、`latent_shape == (4, 7, 7)`、編解碼形狀、以 `latent_loss_fn`
   訓練、取樣、存下的影像是解碼後的 28×28 uint8、`axis == "C"`、`params_ae` 非 None。
3. Flow Matching：參數量與未改動的 `profile.unet` 逐位元相同；監視 `model.forward` 證明 Euler
   的時間輸入是 float 且四步時恰為 `[0, 250, 500, 750]`；`axis == "B"`、`nfe == steps × 2`。
4. DiT：同一份損失訓練；`model(x, t, y)[:3]` 等於 `model(x[:3], t[:3], y[:3])`（注意力不跨 batch
   混合，否則 guidance 的串接會壞）；`axis == "D"`。
5. 以**協定** profile 斷言 DiT 與 U-Net 的參數量差在 10% 內。
6. 設定 E（Phase 8）：共用迴圈訓練 VAE → 載入 EMA（就是最終權重）→ `prior` 與 `gmm` 取樣 → 生成集合 → 完整評估；
   取樣器與像素轉換都問登錄表。
7. 設定 F（Phase 8）：`train_gan` 四次 G 更新 → 載入 G 的 EMA → 登錄表的 `direct` 取樣器（ψ = ∞ 與 ψ = 1）→ 生成集合 → 完整評估。

---

## 14. 已知出入與注意事項

以下是程式與 plan.md 或 docstring 之間的出入，寫在這裡供讀者對照；本文件只記錄，不改程式。

1. **`ScheduleConfig.for_timesteps` 的 docstring 說 `NoiseSchedule` 仍會檢查 ᾱ_T 是否夠小**，
   程式裡 `NoiseSchedule.__init__` 只檢查每個 β 落在 (0, 1)，沒有 ᾱ_T 大小的檢查。
   smoke 排程是否到雜訊由 `test_smoke.py` 的斷言（`sqrt_alphas_cumprod[-1] < 0.01`）把關。
2. **（已解決）`reference.py --all` 的順序**：`main()` 裡的註解原本只寫 judge → ceiling → sanity，程式實際是
   judge → ceiling → floors → sanity，Phase 8 起後面再接 binarise → probe_null → blur；註解已改成實際的順序。編號保留。
3. **`generation_batch = 250`**：理由記在 `EvalConfig` 的 docstring，實際批次寫進每格的
   `generation.generation_batch`。plan.md 的 §3.1 與 §4.6 原本寫 1000，Phase 9 改成 250，`config.py` 的 docstring 也已跟著改寫，
   所以這一條不再是出入。編號保留。
4. **smoke 的訓練子集是 510 張不是 512**：`train_images = 512` 經 `// 10` 後每類 51 張。
   `train_ae.py` 的 smoke 子集是另外寫死的每類 32 / 16 張，不讀 `train_images`。
5. **（已解決，Phase 11）`LatentWrapper.latent_shape` 的 7×7 寫死**：現在由自編碼器設定的 `image_size // 4` 算出，
   MNIST 是 7×7、CIFAR-10 是 8×8。編號保留，以免後面的條號變動。
6. **（已解決，Phase 8）`scripts/sample.py` 只能取樣像素空間的 U-Net**：現在以 `--model` 經登錄表建網路，四個擴散模型都能取樣，
   潛空間的樣本會解碼回像素。
7. **訓練摘要 JSON 是 `overwrite=True`、CSV 是 append**：重訓同一個網路前要先刪 CSV，否則兩次
   執行混在同一個檔案裡（Phase 1F 任務 5 的處理方式）。`epoch_seconds` 只含本次執行的 epoch，
   續跑後不是整個預算的 epoch 數（MNIST 是 40 個）。
8. **`evaluate.py` 的 judge 路徑不加 `smoke_` 前綴**：smoke 評估用的是 `checkpoints/judge.pt`
   （`test_smoke.py` 自己在暫存目錄訓練 smoke judge，不走這條路）。
9. **`training.py` 的兩處條件記錄**：續跑時整個 `_last.pt` 以 `map_location="cpu"` 讀入，generator 的狀態直接 `set_state`
   （v1.0 是讀到裝置上再把狀態張量 `.to("cpu")`；Phase 11 改掉，因為 CUDA 上把 CPU generator 的狀態搬到 GPU 會被 `set_state` 拒收，
   CHANGELOG `2026-09-17-04`、第 17.4 節）；`peak_vram_bytes` 在 CPU 上是 None。
10. **`end_timestamp`** 在 Phase 7 之前寫出的 108 格 JSON 落在評估之前（約提早 40 秒），
    `build_cell_report` 已修，但依 §2.4 第 3 條不為時間戳重跑格位（CHANGELOG `-74`）。
11. **MRD 的 t 值**（Phase 12 起）：plan.md §4.7 第 8 項寫 MRD = t(0.975, 2n − 2)·s·√(2/n)（n = 3 時 2.27 s），
    `aggregate.minimum_resolvable_difference` 在主表裡用的是合併 s 的自由度（各列 n − 1 的和），所以 Phase 12 的主表標
    自由度 32、Phase 13 的標 8、Phase 14 的標 24、Phase 15 的標 36；`T_975` 只列到自由度 20，超過時取自由度 20 的 2.086（自由度 32 的
    正確值約 2.037、24 約 2.064、36 約 2.028，MRD 因此偏保守約 2.4 %、1.1 % 與 2.9 %）。Phase 16 沒有動主表，仍是 Phase 15 的十列、
    標自由度 36；網格各段另算的門檻在 CHANGELOG `2026-10-05-09`。兩點都等作者決定，程式與已產生的表維持原樣。

---

## 15. 附錄

### 15.1 CLI 契約速查（§3.4）

```
uv run python scripts/env_check.py
uv run python scripts/model_report.py --model ddpm_unet_pixel                 # -> results/reference/unet_params.json
uv run python scripts/model_report.py --model ddpm_dit_pixel --match-unet     # -> results/reference/dit_matching.json
uv run python scripts/reference.py --judge | --ceiling | --sanity | --floors | --binarise | --probe-null | --blur | --all | --robust-spaces
uv run python scripts/train.py --model {ddpm_unet_pixel|fm_unet_pixel|ddpm_unet_latent|ddpm_dit_pixel} --train-seed {0|1|2} [--resume]
uv run python scripts/train_ae.py --train-seed 0 [--gate]
uv run python scripts/train_vae.py --model cvae_bern_pixel --train-seed {0|1|2} [--resume] [--likelihood [--iwae-k K] | --gate]
uv run python scripts/train_gan.py --model cgan_sn_pixel --train-seed {0|1|2} [--resume] [--gate]
uv run python scripts/sample.py --checkpoint checkpoints/ddpm_unet_pixel_s0.pt --sampler ddim --steps 50 --w 2.0 [--out PATH] [--model NAME]
uv run python scripts/evaluate.py --cell ddpm_unet_pixel-ddim50-w2.0-s0 [--ablation]
uv run python scripts/run_matrix.py --list | --dry-run | --run [--filter GLOB] | --missing [--ablation]
uv run python scripts/rescore.py --list | --dry-run | --run | --missing | --check [--space NAME | --all-spaces] [--filter GLOB] [--ablation]
uv run python scripts/train_cost.py --list | --dry-run | --run | --missing [--filter GLOB]
uv run python scripts/figures.py [--only ID]
uv run python scripts/aggregate.py
bash scripts/reproduce.sh [--dry-run] [--from STAGE] [--dataset cifar10|cifar10_b2|cifar10_primary]
uv run pytest [-m "not smoke"]
```

每支腳本都接受 `--smoke`，開頭印完整設定，任何斷言失敗就非零退出。`train.py` 在 CIFAR-10 的先導目錄另接受四個預算探針名，
`train_vae.py` 與 `train_gan.py` 的 `--model` 也接受 §6 的變體名；`--robust-spaces` 不在 `--all` 裡。

### 15.2 結果 JSON 的鍵

cell JSON `results/cells/{cell_id}.json`：

```
cell_id, model, axis, sampler, steps, w, knob, knob_value, train_seed, valid   （knob、knob_value 是 Phase 8 加的；v1.0 的 108 份沒有）
metadata:     start_timestamp, end_timestamp, argv, git_commit, torch, cuda, cudnn, gpu, config,
              seeds {train, gen, tstr, fit}, checkpoint, generated_file
generation:   generation_seconds, generation_seconds_per_image, generation_batch,
              clip_fraction, max_abs, nonfinite_count, peak_vram_bytes
tstr:         accuracy, per_class, confusion, train_accuracy
trts:         accuracy, per_class, confusion, errors
features:     fd, prdc {precision, recall, density, coverage, k, per_class, labels_source}
memorization: tau, mem_rate, min_dist, median_dist, hist, nearest（只有旋鈕主值且種子 0 的格位）
efficiency:   params, params_ae, params_decoder, gflops_forward, gflops_decoder, nfe,
              train_seconds, ae_train_seconds, gen_seconds, gen_seconds_per_image
```

訓練摘要 `results/train/{model}_s{seed}.json`：`model`、`train_seed`、`params`、`steps`、
`expected_steps`、`steps_per_epoch`、`epochs`、`final_loss`、`last_epoch_mean_loss`、`total_seconds`、
`epoch_seconds`、`loss_curve`、`loss_curve_stride`、`peak_vram_bytes`、`snapshot_epochs`、
`checkpoint`、`metadata`。

自編碼器 `results/train/ae_s0.json`：`kind`、`train_seed`、`params`、`params_decoder`、`epochs`、
`final_loss`、`epoch_losses`、`ae_train_seconds`、`scale_factor`、`latent_std`、`test_mse_per_image`、
`test_mse_per_pixel`、`test_psnr_db`、`test_kl_per_image`、`metadata`。

參考值 `results/reference/`：

| 檔案 | 鍵 |
|---|---|
| `judge.json` | `kind`, `test_accuracy`, `test_per_class`, `test_confusion`, `train_accuracy`, `train_seconds`, `params`, `epochs`, `final_loss`, `epoch_losses`, `metadata` |
| `real_ceiling.json` | `kind`, `accuracy_mean`, `accuracy_std`, `runs`, `judge_test_accuracy`, `judge_test_per_class`, `real_vs_real`, `metadata` |
| `metric_sanity.json` | `kind`, `fd_real_vs_real_halves`, `fd_noise_vs_real`, `prdc_real_vs_real`, `tau`, `null_rate`, `null_hist`, `calibration_count`, `measurement_count`, `fd_floor`, `metadata` |
| `loss_floors.json` | `kind`, `definition`, `mean_alpha_bar`, `constant_variance_threshold`, `t_grid`, `eps_pixel`, `eps_latent`, `velocity_pixel`, `metadata` |
| `unet_params.json` | `model`, `input_shape`, `params`, `gflops_forward`, `metadata` |
| `dit_matching.json` | 同上加 `matching {target_params, target_source, tolerance, fixed, candidates, chosen}` |

生成集 sidecar `generated/{cell_id}.json`：`cell_id`、`count`、`per_class`、`generation`、
`git_commit`、`metadata`；Phase 8 起另有 `knob`、`conditional`、`paired_across_knob`，以及 `gauss`／`gmm` 取樣器的 `fit`。

### 15.3 checkpoint 的鍵

| 檔案 | 鍵 |
|---|---|
| `{model}_s{seed}_last.pt` | `model`, `ema`, `optimizer`, `step`, `epoch`, `total_seconds`, `train_seed`, `data_generator_state`, `noise_generator_state`, `loss_curve_state`, `peak_vram_bytes` |
| `{model}_s{seed}.pt` | `model`, `ema`, `optimizer`, `step`, `epoch`, `total_seconds`, `train_seed` |
| `ae_s{seed}.pt` | `model`, `config`, `scale_factor`, `train_seed` |
| `judge.pt` | `model`, `config`, `seed` |

### 15.4 三個取樣器的統一介面

```
ancestral_sample(model, schedule, shape, labels, *, w, generator, device, x_init=None, on_step=None)
ddim_sample     (model, schedule, shape, labels, *, steps, w, generator, device, eta=0.0, x_init=None, on_step=None)
euler_sample    (model,           shape, labels, *, steps, w, generator, device, x_init=None, on_step=None)
```

全部 `@torch.no_grad()`，全部檢查 `x.shape[0] == labels.shape[0]`，全部回傳未 clamp 的張量，
全部經 `guided_prediction` 取預測。`on_step` 在 DDPM/DDIM 傳擴散時間步，在 Euler 傳已完成步數。
`x_init` 對 DDPM/DDIM 是 x_T，對 Euler 是 x_0；同一個高斯抽樣位在路徑的相反兩端。

---

## 16. Phase 8 到 Phase 10 的增補

第 1 到 15 節描述 v1.0（Phase 7 定案）的程式。本節補上之後三個 phase 加進來的模組與腳本，順序與前面相同：
先登錄表與網路，再訓練、取樣、矩陣、參考值、評估的延伸，最後是表與圖、歸檔與重現。這裡同樣只描述程式行為，
量測值一律在 `results/` 與 CHANGELOG。

### 16.1 登錄表：`src/genlab/registry.py`

每個模型名對應一個 `ModelSpec`：家族（`diffusion`、`vae`、`gan`、`ae_prior`）、訓練目標、操作空間、允許的取樣器、
主表用的 (取樣器, 步數)、視覺化取樣器、checkpoint 的檔名與種子規則、取樣器輸出到像素的轉換（`identity`、
`decode_latent`、`unit_to_signed`）與旋鈕。腳本不再用模型名比對字串，一律問登錄表（仍有兩處直接看名字：`train.py` 以 `base_model(...) == "ddpm_dit_pixel"` 決定設定要印哪一行，
`reproduce.sh` 的 `train_script_for` 以名字的前綴挑訓練腳本）：`build_network` 建網路、
`load_trained` 載 EMA 權重與需要的自編碼器、`build_sampler` 組出取樣器（`gauss`／`gmm` 在這裡就地擬合事後密度）、
`sample_shape` 與 `pixel_transform` 告訴 `generate_set` 取樣器在哪個空間。消融變體也是模型名：`config_for` 把
`matrix.VARIANTS` 的覆寫套進對應的設定區塊，`gan_config_for` 是 F0 走 `profile.gan2014`、其餘走 `profile.gan` 的唯一出處。

### 16.2 設定 E：`nn/vae.py`、`baselines/vae.py`、`scripts/train_vae.py`

`CVAE` 是 M2 式的類別條件卷積 VAE：編碼器看影像加十個 one-hot 常數通道，輸出 (μ, log σ²)；解碼器看 z 與標籤嵌入，
輸出 logits ℓ。似然與資料表示法成對地住在 `baselines/vae.py`：Bernoulli 配動態二值化（主設定）、continuous
Bernoulli 配灰階、去量化或扭曲、單一 σ 的高斯；`prepare_inputs` 決定編碼器看什麼、似然給什麼打分。`decode` 回解碼器
均值：Bernoulli 與高斯是 σ(ℓ)，continuous Bernoulli 是 μ(λ)，扭曲變體再以 f_γ⁻¹ 映回 [0, 1]。`train_vae.py` 走共用的
`training.train()`；訓練完算閘門 G-E(ii) 的統計量與保險絲（|ℓ| 的 99 百分位、每像素重建對數似然）寫進摘要。
`--likelihood` 算測試集的 ELBO 與類別邊際的 IWAE（k 不是協定值時檔名帶 `_k{k}`），`--gate` 對既有 checkpoint
重算閘門並寫回摘要。

### 16.3 設定 F 與 F0：`nn/gan.py`、`baselines/gan.py`、`training_gan.py`、`scripts/train_gan.py`

F 是 DCGAN 尺度的條件 GAN：生成器用條件 BatchNorm、判別器用投影式條件與 spectral normalization（冪迭代自己寫）。
F0 是 2014 年的 MLP 條件 GAN（maxout、SGD 動量排程、原版損失）。損失與正則項（hinge、非飽和、minimax、R1、正交）在
`baselines/gan.py`。`training_gan.train_gan` 是另一個迴圈：每次 G 更新前走 n_dis 次 D 更新、生成器 EMA、每個
epoch 在 judge 空間量一次固定 z 的 FD 探針、結束前重算 EMA 生成器的 standing statistics；checkpoint 的 `ema` 就是
取樣用的生成器，所以其他腳本讀 GAN 與讀其他網路的方式相同。閘門 G-F(iii) 的漂移量 B 由 `fd_stability_statistics`
從 `fd_curve` 算出，`--gate` 對既有摘要重算。

### 16.4 一次前向的取樣器與事後密度：`baselines/samplers.py`、`baselines/density.py`

四個一次前向的取樣器與擴散取樣器共用 `(shape, labels, 旋鈕值, generator, device)` 的呼叫：`prior`（先驗乘上溫度 τ）、
`direct`（截斷常態的反 CDF，閾值 ψ）、`gauss` 與 `gmm`（在訓練集的後驗均值上逐類擬合全共變異高斯或對角 GMM，
種子 `fit_seed(model, train_seed)`）。同一個 `gen_seed` 在不同旋鈕值下抽到同一批雜訊，影像逐張配對。

### 16.5 旋鈕文法與兩個矩陣：`matrix.py`

cell id 推廣成 `{model}-{sampler}{steps}-{knob}{value}-s{seed}`，旋鈕由取樣器決定（w、τ、ψ），一次前向的步數寫 1，
ψ = ∞ 寫 `psiinf`；`Cell.of` 以旋鈕名建格位，舊的 `Cell(model, sampler, steps, w, seed)` 仍可用。`build_matrix()`
的前 108 格是 v1.0 的七族，接著是 Phase 8 的 E、E 的 gmm、F、F0、C-link，最後是 Phase 9 的 C-link 種子 1、2；
測試逐字凍結前 147 個 id。`build_ablation_matrix()` 由 `VARIANTS` 與 `E_LIK_VARIANTS` 產生，寫到
`results/phase8/ablation/`，不進主表、F1–F10 與等效 w 表。

### 16.6 參考值的增補：`scripts/reference.py`

`--binarise`（E 家族的域偏移地板與二值化的 TSTR 天花板）、`--probe-null`（GAN 探針的 null 與探針自己的地板）、
`--blur`（模糊的真實影像在 judge 空間的 PRDC）。Phase 9 把三段共用的計算抽成函式：`train_judge_network`（judge 的
配方，種子與架構由呼叫端給）、`blur_rows` 與 `binarise_shift_row`（對任何有 `embed` 的空間算參考列）。
`--robust-spaces` 用它們訓練 `judge_s1` 與 `judge_f64`、擬合像素 PCA，並把五個空間各自的參考列寫到
`results/robustness/reference/`；已經存在的 judge 與 PCA 不重訓，協定 judge 的參考列另與 `results/reference/` 比對。

### 16.7 特徵空間的穩健性：`eval/feature_spaces.py`、`scripts/rescore.py`

`feature_spaces.py` 定義五個空間（協定 `judge`、`judge_s1`、`judge_f64`、`ae_s1`、`pixel_pca`）：分類器空間就是
`Classifier`，`EncoderSpace` 取自編碼器的後驗均值攤平，`PixelPCASpace` 在 float64 下投影到主成分上；三者都有
`embed`，所以 `nn.classifier.embed` 與 `report.feature_metrics` 原樣適用。`feature_block` 是 `feature_metrics` 的
同一個算式，只是真實測試集的特徵由呼叫端算好傳進來；`agreement` 比對協定 judge 的重打分與 cell JSON。
`rescore.py` 只經 `generate.load_generated` 讀集合、絕不補生成、紀錄永不覆寫；無條件的格位在每個空間都用協定
judge 的預測分組；`--check` 在容差之內才通過。

### 16.8 表、圖與檢視頁：`scripts/aggregate.py`、`scripts/figures.py`

Phase 8 加了主表的 E、F 列與未銳利化操作點表、等效 w 表、消融表（含 E-lik 的三種子摘要與 λ 對均值的成像對照、
矩陣外的歸檔紀錄）、VAE 似然表、F9 與 F10。Phase 9 加了 `robustness.{md,csv}`：把一個空間的紀錄蓋在 cell JSON 上
（TSTR 不動，TRTS 只有分類器空間有），用既有的列選擇函式算次序，對協定 judge 算 Kendall τ-b 並寫判定句。
檢視頁補上主表、格位瀏覽器（連到 V2、V11、V12 的既有檔案）與無效格位清單。Phase 10 加了 `train_cost.{md,csv}` 與
它的檢視頁小節：每個配方的訓練 FLOPs、受控短跑的估計、記錄的秒數與比值；epoch 警告改讀兩個矩陣的訓練摘要，另加「整段變慢」的警告。兩支腳本的 `--smoke` 改寫到
`figures/smoke/` 與 `results/tables/smoke/`，不再碰追蹤中的正式輸出。

### 16.9 歸檔：不刪除，只搬移

不屬於任何矩陣的紀錄依作者的規則只搬不刪：同 id 已以解碼器均值重跑的 λ 成像紀錄在
`results/phase8/ablation/superseded_lambda/`，其餘矩陣外的紀錄（舊主設定的 τ 掃描與 gauss、舊變體
`cvae_cb_pixel_bern` 的格位、訓練摘要與似然）在 `results/phase8/archive/`，對應的生成集合在
`generated/superseded_lambda/` 與 `generated/archive/`，沒有任何圖索引的舊圖在 `figures/archive/`。
`aggregate.py` 列出這些紀錄並標上「歸檔」，不進任何統計。

### 16.10 `scripts/reproduce.sh` 的十一個階段

`env → reference → ae → train → baselines → matrix → ablation → robustness → train_cost → figures → aggregate`。`baselines`
訓練 E、F、F0 的三個種子並算 E 的似然；`ablation` 的變體與種子清單由 `matrix.py` 列出（Python 對管線寫出的 CRLF
先去掉，否則每行最後一個種子的存在檢查會落空）；`robustness` 訓練 `ae_s1`（重建閘門只記錄不擋）、跑
`reference.py --robust-spaces`、兩個矩陣各重打分一次並 `--check`；`train_cost` 跑 `train_cost.py --run`，錨點沒過時
只印一行、不中斷後面的階段。

### 16.11 訓練成本：`registry.training_loss_fn`、`eval/efficiency.count_training_gflops`、`scripts/train_cost.py`

記錄的 `total_seconds` 是 wall-clock，同一時段別的程式佔用機器也算在裡面。Phase 10 把擴散的訓練損失從 `train.py` 搬進
`registry.training_loss_fn`（VAE 回負 ELBO，GAN 家族有自己的迴圈），量測與訓練用的是同一個損失；`registry.trained_recipes`
是有自己訓練的模型名清單。`count_training_gflops` 是不關梯度的 `count_gflops`，數得到反向傳播。`train_cost.py` 對每個配方
做兩件事：`FlopCounterMode` 包住 `training.train` 或 `training_gan.train_gan` 跑 2 步與 4 步，差的一半是一步的計算量；
同一個函式在新的子行程裡跑 1 個暖身加 3 個計時 epoch，最快的計時 epoch × 40 是無干擾訓練秒數的估計。短跑的 checkpoint
寫到暫存目錄（換掉 `training.CHECKPOINT_DIR` 這一個名字，兩個迴圈都經 `checkpoint_paths` 取路徑）。一批短跑前後各量一次
`cvae_bern_pixel` 與 `ddpm_unet_pixel`，都落在它們記錄的中位數 epoch ±10 % 之內，暫存的紀錄才搬進 `results/train_cost/`。
`aggregate.py` 把兩種量測與記錄值並列成 `train_cost.{md,csv}`，比值大於 1.15 的記錄標為整段變慢。

## 17. Phase 11 的增補：CIFAR-10 先導

Phase 11 在分支 `cifar10-pilot` 上把同一套程式搬到 CIFAR-10（32×32 RGB，10 類），用一個訓練種子跑先導。原則是 MNIST 的
每一個行為都不變：倉庫根目錄仍是 MNIST，主矩陣、消融矩陣、配方清單與每一份 MNIST 表的內容都相同。本節同樣只描述程式
行為，量測值在 `runs/cifar10/results/` 與 CHANGELOG。

### 17.1 資料集綁定：`config.dataset_name`、`DataConfig`、`runs/cifar10/dataset.json`

程式的輸出路徑本來就相對於工作目錄。一個目錄有 `dataset.json`（`{"dataset": "cifar10"}`）就是 CIFAR-10，沒有就是 MNIST；
`get_profile` 依它回傳 `cifar10_profile()` 或 MNIST 的 profile，設了 `GENLAB_DATASET` 就必須相符，否則報錯。只開分支
隔離不了：分支帶著版控的 MNIST 格位，同一個 id 的 CIFAR-10 格位會被跳過，訓練摘要與參考值會被覆寫。`DataConfig`
（名字、通道、邊長、切分大小）寫進每份紀錄的 `metadata.config`，一個數字屬於哪個資料集可以從它自己的 JSON 讀出來。

### 17.2 資料與形狀：`data.load_split`、`config.with_dataset_shapes`

CIFAR-10 走 `torchvision.datasets.CIFAR10`（下載時驗 md5）：uint8 的 (N, 32, 32, 3) 轉成 (N, 3, 32, 32)，經同一條路徑映到
[-1, 1]，切分大小有斷言，沒有資料增強。`with_dataset_shapes` 只把通道數與邊長寫進每個網路的設定，寬度、深度與配方不變；
自編碼器的潛碼因此是 4×8×8，VAE 與 GAN 的解碼器從邊長的四分之一起算。腳本裡原本寫死的形狀（訓練快照的噪音、重建與
保險絲的像素數、合理性檢查的噪音、逐通道的模糊核、`model_report.py`、`sample.py`）改讀 profile。

### 17.3 先導的設定：`cifar10_profile()`

與 MNIST 的協定只差四件事。預算以步數計不變，48 個 epoch 就是同樣的步數，GAN 的 G 更新數也相同；閘門只記錄不擋：
judge 的最低準確率不擋，`AETrainConfig.enforce_gate` 關掉，重建閘門的兩個差距、門檻與 `passed` 寫進 `ae_s0.json` 的
`gate`，G-E(ii) 與 G-F(iii) 照舊寫進 VAE 與 GAN 的摘要；`mem_hist_max` 由規則決定：`memorization.calibrate` 另外回傳
真實測試集到訓練集最近鄰距離的分位數，`reference.py --sanity` 記下分位數與規則算出的值（第 99.9 百分位無條件進位），
那個值在一個 commit 裡寫進 `config.CIFAR10_MEM_HIST_MAX`，是 None 的時候 `evaluate.py` 拒絕評估。

### 17.4 先導矩陣與預算探針：`matrix.build_pilot_matrix`、`PILOT_VARIANTS`、`training.prepare_continuation`

`build_matrix()` 在 CIFAR-10 目錄回傳先導矩陣（四個擴散設定以 50 步的確定性取樣器在 w = 1 與 w_main，E、F、C-link，
預算探針），`build_ablation_matrix()` 回傳空清單；`build_main_matrix()` 是不看目錄的 §6 主矩陣，先導表外推研究成本時用。
兩個新的 (模型, 取樣器) 配對 (`ddpm_unet_latent`, `ddim`) 與 (`ddpm_dit_pixel`, `ddim`) 分別屬於軸向 C 與 D。

預算探針 `ddpm_unet_pixel_b2`、`ddpm_unet_pixel_b4`、`ddpm_dit_pixel_b2`（Phase 12 任務 3(c) 另加第四個 `ddpm_dit_pixel_b4`）放在自己的表 `PILOT_VARIANTS`，只覆寫 epoch 數並
記下從哪個網路接著訓練；MNIST 列舉變體的地方仍只讀 `VARIANTS`，名字的解析讀合併的 `ALL_VARIANTS`。`registry.build_network`
依 `base_model` 決定骨幹：比對名字本身會把 DiT 的探針建成 U-Net（CHANGELOG `2026-09-17-05`）。

接續續訓：`prepare_continuation` 在探針自己還沒有 `_last.pt` 時確認 origin 已跑完，把 origin 的 `_last.pt` 複製過來並回傳
出處（origin、檔案、epoch、step、秒數），`train.py` 把它寫進摘要的 `resumed_from`；`continuation_provenance` 單獨重建出處，
給第一次接續就被中斷、之後以 `--resume` 續跑的那一次用。訓練迴圈沒有依總步數而定的排程，`_last.pt` 帶著模型、EMA、
optimizer 與資料、雜訊兩個 generator 的狀態，所以接續就是同一個網路訓練得更久（CPU 上的測試逐位元比對一次跑完）。
兩個訓練迴圈續跑時都把 `_last.pt` 讀到 CPU：在 CUDA 上以 `map_location=device` 讀，CPU generator 的 ByteTensor 狀態會被
搬到 GPU，`Generator.set_state` 拒收（CHANGELOG `2026-09-17-04`）；模型、EMA 與 optimizer 的狀態由各自的 `load_state_dict`
搬到參數所在的裝置。

### 17.5 先導的輸出：`scripts/aggregate.py`、`scripts/figures.py`、`scripts/reproduce.sh`

`aggregate.py` 在 CIFAR-10 目錄走 `pilot_main`，只寫 `results/tables/pilot.{md,csv}` 與先導的 `figures/index.html`。先導表的
六節：參考值與閘門（門檻欄是 MNIST 的值，只供對照）；每個先導格位一列；預算探針，次序只在基準與 DiT 都有的預算上比；
三條繼續條件，第一條在 w = 1 與 w_main 各自判定、任一個成立就成立、缺格位是資料不全，第二與第三條列出數字、由作者判定；
五個方向檢查，先導與倉庫根目錄的 MNIST 表（`main_table.csv`、`unsharpened.csv`、`equivalent_w.csv`）用同一組判定函式；
三種子研究的 GPU-小時外推，組成是 §6 的主矩陣（E 換成 `cvae_bern_pixel_sigma`、不含先導沒有建的 F0），速率來自先導的
紀錄，每格評估秒數沿用 `run_matrix.measured_evaluation_seconds`。`pilot.csv` 是長格式，每一列一個數字或一個判定。
先導的頁是頁首、進度、先導表、只連 V2 的格位瀏覽器與兩個訓練目錄的摘要。

`figures.py` 在 CIFAR-10 目錄只畫 V2（`figure_ids`），`--only` 指定其他圖時報錯。`reproduce.sh --dataset cifar10` 切到
`runs/cifar10/`、設 `GENLAB_DATASET`，腳本改從 `../../scripts/` 找，七個階段 `env → reference → ae → train → matrix → figures →
aggregate`；`reference` 不含 `--binarise`，`train` 依序訓練種子 0 的六個網路（E 的摘要在消融的訓練目錄）再接三個預算探針（Phase 12 加的 `ddpm_dit_pixel_b4` 不在 `PILOT_RUNS` 裡，
`reproduce.sh` 不訓練它）。

## 18. Phase 12 的增補：CIFAR-10 三種子研究

Phase 12 依先導的結果把同一套矩陣在 CIFAR-10 上重做一次：三個訓練種子、兩倍訓練預算、另一個執行目錄。MNIST 與先導的
每一個行為都不變。本節只描述程式行為，量測值在 `runs/cifar10_b2/results/` 與 CHANGELOG。

### 18.1 標記檔長出三個欄位：`config.RunMarker`、`run_marker()`

`dataset.json` 除了 `dataset` 再帶 `study`（`pilot`／`main`，沒寫是 `pilot`）、`budget_multiplier`（沒寫是 1）與
`ae_z_channels`（沒寫是 `AEConfig` 的值）。`run_marker()` 是唯一的讀取點，值不合文法就報錯；`dataset_name()` 改成讀它。
為什麼要分目錄而不是分支或後綴：cell id 的文法是 `{model}-{sampler}{steps}-{knob}{value}-s{seed}`，**不帶預算**，
而 §2.4 第 3 條是「已有 JSON 就跳過、永不覆寫」——先導的格位（當時 20 格，本期任務 3(c) 之後 22 格）裡有 14 格的 id 與研究種子 0 的格位相同，同一個目錄會讓
主表的種子 0 是 1× 預算、其餘是 2×，而且沒有任何錯誤訊息。`tests/test_phase12_study.py` 直接把這 14 個相撞的 id 釘成測試。

### 18.2 預算倍數：`cifar10_profile(budget_multiplier, ae_z_channels)`

倍數只放大 epoch 數與 GAN 的更新數（2 倍 = 96 個 epoch、37,440 步，每個 epoch 仍 390 步），學習率、EMA、評估常數與
網路設定一個都不動；profile 的 `name` 變成 `cifar10_b2`，所以每份紀錄的 `metadata.config` 自己說得出是哪一期。
自編碼器的 epoch 數不隨倍數放大（它是第一階段的參考物，不是被比較的配方）。

### 18.3 研究矩陣與取樣器協定：`matrix.build_cifar10_study_matrix`、`registry.protocol_cells`

研究矩陣是 §6 的 150 格（三個種子）：w 網格走 DDIM-50／Euler-50，祖先取樣 1000 步只留 w = 1 與 w_main 兩點。
`build_matrix()` 依標記分派（倉庫根目錄 153、先導 22、研究 150）。`protocol_cells()` 在 CIFAR-10 目錄把基準、潛空間與
DiT 的協定格位換成 DDIM-50，MNIST 不變——F 系列與 V 系列因此在 CIFAR-10 上畫的是 50 步的點。
`cifar10_range_check_cells()` 是任務 5 先跑的 24 格（四個擴散配方 × w ∈ {1, w_main} × 三種子）。

### 18.4 解析度：`pooled_seed_std`、`minimum_resolvable_difference`、`seed_std_interval`

MRD = t(0.975, dof)·s·√(2/n)，s 是各列種子標準差的合併值（權重是各自的自由度）。`seed_std_interval` 給 s 的 χ² 95 % 區間，
χ² 分位數用自己寫的正規化下不完全 gamma 加二分求，不為了兩個分位數引入 scipy。主表把 MRD 放在 mean ± std 的下一列
（它是每個指標一個值、不是每列一個值），另有一節列出合併 s、它的區間與自由度。

### 18.5 主表與圖：`aggregate.study_main`、`write_study_main_table`、`make_f11`

`aggregate.py` 在 `study = main` 的目錄走 `study_main()`：九列在 w_main、七個擴散設定在 w = 1、MRD 列與 MRD 段、
coverage 與 recall 的排序不一致時點名、重建閘門沒過時的「軸向 C 的資訊上限」段。欄位比 MNIST 主表多一欄 recall。
任一格 `metadata.config` 記的預算或資料集與本期不符，出表直接以 `SystemExit` 拒絕（第二道保險）。
F 系列在研究目錄照畫，另加 F11：先導目錄 1×／2×／4× 的預算探針對上研究目錄三種子的 2×。F11 是本專案唯一一次跨執行
目錄讀取（讀 `../cifar10/results/cells/`），路徑寫在 caption 裡，先導目錄只讀不寫；先導目錄或 MNIST 根目錄跑到它時回 `None`。

### 18.6 圖的形狀不再寫死：`figures.pixel_shape`、`labelled_grid`

V 系列原本寫死 MNIST 的 (1, 28, 28)（先導只畫 V2，所以沒暴露）。`pixel_shape(profile)` 從 profile 給出 (C, H, W)，
`noise_shape` 再處理潛空間模型；`labelled_grid` 依輸入通道數決定走灰階還是 RGB 畫布；V8 的潛碼平面放大到影像邊長，
彩色資料集複製成三通道才疊得起來，欄標籤依 z_ch 產生（z_ch = 12 就有 12 欄）。`figure_ids` 依標記的 `study` 決定：
先導目錄只有 V2，研究目錄畫整個 V 系列。

### 18.7 重現：`reproduce.sh --dataset cifar10_b2`

同樣七個階段，工作目錄換成 `runs/cifar10_b2/`，`GENLAB_DATASET` 仍是 `cifar10`（`--dataset` 的值是執行目錄的名字）。
`train` 階段是六個配方 × 三個種子、沒有預算探針；`matrix` 是 150 格。judge 的 checkpoint 與參考 JSON 由先導複製而來
（同一個特徵空間），其中 `loss_floors.json` 在換成 z_ch = 12 的自編碼器之後重算。


## 19. Phase 13 的增補：CIFAR-10 成為主資料集

Phase 13 不再讓 CIFAR-10 沿用 MNIST 的協定：訓練預算、judge 的門檻、自編碼器的重建閘門與取樣器協定都改由 CIFAR-10 的
量測訂出（plan.md §4.9 Phase 13），基準 DDPM 在第三個執行目錄 `runs/cifar10_primary/` 從零重訓。倉庫根目錄（MNIST）、
先導目錄與 Phase 12 研究目錄的每一個行為都不變。本節只描述程式行為，量測值在 `runs/cifar10_primary/results/` 與 CHANGELOG。

### 19.1 標記檔的第三個期別：`config.STUDIES`、`get_profile`

`study` 的合法值多一個 `primary`。`get_profile()` 看到 `dataset = cifar10` 且 `study = primary` 時回傳
`cifar10_primary_profile(budget_multiplier, ae_z_channels)`，其餘分派照舊。新目錄的標記檔是
`{"dataset": "cifar10", "study": "primary", "budget_multiplier": 4, "ae_z_channels": 12}`，`data/` 是指向先導目錄的 junction
（同一份下載好的 CIFAR-10，不重下）。為什麼又要一個目錄：Phase 13 的 12 個 cell id 全部也在 Phase 12 的研究矩陣裡——
cell id 不帶預算，也不帶 judge——同一個目錄會讓 4× 的執行在「已有 JSON 就跳過」的規則下沿用 2× 的格位；
`tests/test_phase13_primary.py` 把這 12 個相撞的 id 釘成測試。標記檔要用 Python 寫：PowerShell 的
`Out-File -Encoding utf8` 會帶 BOM，`json.loads` 直接失敗。

### 19.2 Phase 13 的 profile：`config.cifar10_primary_profile`

由 `cifar10_profile()` 出發，只改四件事：預算預設 4 倍（192 個 epoch、74,880 步，GAN 的更新數同樣放大）；judge 的
`min_test_accuracy` 改成 0.80 並且 `enforce_min_accuracy = True`；自編碼器的重建閘門重新打開（TSTR 差的門檻 1.5 pp 會擋，
judge 差只記錄）；自編碼器訓練加上 `grad_clip = 1.0`。潛碼通道數預設 12。profile 的 `name` 是 `cifar10_primary_b4`，
每份紀錄的 `metadata.config` 自己說得出是哪一期。網路、optimizer、EMA、評估常數、`w_main` 與 `mem_hist_max` 都沿用。

### 19.3 自編碼器的閘門門檻進設定、梯度裁剪：`AETrainConfig`、`scripts/train_ae.py`

`AETrainConfig` 多四個欄位：`gate_tstr_pp`、`gate_judge_pp`、`gate_judge_enforced` 與 `grad_clip`。`train_ae.py` 不再寫死
1.0／0.5 pp，閘門讀設定判定；摘要的 `gate` 區塊另記 `judge_gap_enforced`、`tstr_gap_passed` 與 `judge_gap_passed`，
哪一半沒過看得出來。judge 差可以單獨不擋，是因為 CIFAR-10 的 judge 讀真實影像本身只有八成多，擋那一項說的是 judge
而不是自編碼器。`grad_clip` 是 `None` 時不裁剪——MNIST 與 Phase 11、12 的自編碼器都是這樣訓練的，那些紀錄逐位元不變；
Phase 13 的 profile 設 1.0，與擴散網路的 `TrainConfig.grad_clip` 相同。第一次訓練在第 26 個 epoch 發散
（CHANGELOG `2026-09-22-05`），那一次的摘要留在 `results/phase13/ae_diverged_no_grad_clip.json`，不被覆寫。

### 19.4 基準矩陣與每個設定兩列的主表：`matrix.build_cifar10_primary_matrix`、`aggregate.CIFAR10_PRIMARY_ROWS`

矩陣在這一期是 §6 的 12 格（Phase 14 到 16 往後附加成 36、54、156 格，第 20 到 22 節）：`ddpm_unet_pixel` 在 DDIM-50 與祖先取樣 1000 步兩個取樣器、w ∈ {1, w_main}、三個種子。
`build_matrix()` 依標記分派（倉庫根目錄 153、先導 22、研究 150、主資料集 12）。`aggregate.py` 讓 `primary` 與 `main`
走同一條 `study_main()`，差別只有列組、標題與說明：`CIFAR10_PRIMARY_ROWS` 每個設定兩列（1000 步與 50 步），同一組權重上
兩列的差是取樣器；表頭寫明 TSTR 與 `mem_rate` 不經過 judge、可與 Phase 11／12 直接比較，TRTS、FD 與 PRDC 經過重訓的
judge、只能近似比較；未銳利化那一節的說明依期別寫，主資料集的表只有擴散設定。MRD 與 Phase 12 相同（第 18.4 節），
合併的自由度是列數乘上種子數減一。F11（預算探針）只在 `study = main` 的目錄畫。

### 19.5 重現：`reproduce.sh --dataset cifar10_primary`

同樣七個階段，工作目錄換成 `runs/cifar10_primary/`，`GENLAB_DATASET` 仍是 `cifar10`。`reference` 在這個目錄重訓 judge、
重算每一份參考值（不從別的目錄複製），judge 的 0.80 與自編碼器的 TSTR 閘門會讓腳本以非零結束；`train` 在 Phase 13
只訓練基準的三個種子，估時依那三個網路的摘要算；`matrix` 在這一期是 12 格。

## 20. Phase 14 的增補：軸向 B 與 D 在新協定下

Phase 14 在 Phase 13 的執行目錄裡訓練 Flow Matching 與 DiT（各三個種子，同樣 74,880 步），用它們那一族的兩個協定取樣器
評估，與基準的兩列並排。沒有新的常數（plan.md §4.9 Phase 14）；Phase 13 的 12 格、MNIST、先導與 Phase 12 的目錄都不動。
本節只描述程式行為，量測值在 `runs/cifar10_primary/results/` 與 CHANGELOG。

### 20.1 只往後附加的矩陣：`matrix.build_cifar10_primary_matrix`

矩陣由三個「模型 × 兩個取樣器」的族依序組成：基準（DDIM-50、祖先 1000）、Flow Matching（Euler-50、Euler-1000）、DiT
（DDIM-50、祖先 1000），每個取樣器 w ∈ {1, w_main} × 三個種子，共 36 格。Phase 13 的 12 格仍在最前面、id 與位置都沒變：
它們已有 JSON，`run_matrix.py` 靠 id 跳過，所以擴充只能往後接，`tests/test_phase14_axes.py` 把前 12 個 id 逐字釘住。
Flow Matching 的 1000 步取樣器是 1000 個等距 Euler 步（§4.9 Phase 13 第 4 點），步數取 `EvalConfig.ancestral_steps`，
冒煙設定因此跟著變小；它的 NFE 在 w = 1 是 1000、w = 2 是 2000，與祖先取樣相同。取樣器本身不必改：
`registry.diffusion_sampler` 的 Euler 本來就從格位讀步數。

### 20.2 主表的六列：`aggregate.CIFAR10_PRIMARY_ROWS`

每個模型兩列，1000 步在前、50 步在後（基準、B、D），列組的 (模型, 取樣器, 步數) 與矩陣一致（測試釘住）。
同一組權重上兩列的差是取樣器；軸向 B 的比較對象是同步數的基準權重（Euler-50 對 DDIM-50、Euler-1000 對祖先 1000，
目標、機率路徑與積分器一起換，§1.2），軸向 D 的比較對象是同取樣器的基準。MRD 合併主表與未銳利化兩張表所有有資料的列；
列數變多之後自由度是 24，超過 `T_975` 列到的 20，程式取 20 的 t 值（第 14 節第 11 條）。

### 20.3 重現：`reproduce.sh --dataset cifar10_primary`

`PRIMARY_MODELS=(ddpm_unet_pixel fm_unet_pixel ddpm_dit_pixel)`：`train` 階段是三個配方 × 三個種子，已有 checkpoint 與摘要
的跳過（Phase 13 的基準）；估時的網路清單由這個目錄的矩陣決定。`matrix` 在這一期是 36 格，Phase 13 的 12 格被跳過（Phase 16 之後是 156 格，第 22.5 節）。
（Phase 15 把這個清單換成帶摘要目錄的 `PRIMARY_RUNS`，見第 21.5 節。）

## 21. Phase 15 的增補：軸向 C 與 E、F 兩個家族在新協定下

Phase 15 在 Phase 13 的執行目錄裡訓練潛空間的擴散網路、VAE 與 GAN（各三個種子，同樣 74,880 步或 G 更新），把主表剩下的
四列補齊：軸向 C 的兩個協定取樣器，E、F 各一列。沒有新的常數（plan.md §4.9 Phase 15）；Phase 13–14 的 36 格、MNIST、先導與
Phase 12 的目錄都不動。本節只描述程式行為，量測值在 `runs/cifar10_primary/results/` 與 CHANGELOG。

### 21.1 矩陣的 54 格：`matrix.build_cifar10_primary_matrix`

第四個「模型 × 兩個取樣器」的族是 `ddpm_unet_latent`（DDIM-50、祖先 1000，w ∈ {1, w_main} × 三個種子，12 格），接在
Phase 14 的 36 格之後；再後面是兩個家族各 3 格：`cvae_bern_pixel_sigma` 的 `prior`（τ_main）與 `cgan_sn_pixel` 的 `direct`
（ψ_main）。家族的格位用 `Cell.of(..., knob, value, seed)` 建：一次前向，`steps` 是 1、NFE 是 1、`w` 是 None，旋鈕由取樣器決定
（§4.8）。它們只有主值一個點，因為主值同時是旋鈕的恆等值（`matrix.UNSHARPENED_KNOB_VALUE`：τ = 1、ψ = ∞）——擴散設定要
w_main 與 w = 1 兩格才分別有「主表的點」與「未銳利化點」，家族一格就兩者都是。`tests/test_phase15_families.py` 把前 36 個 id
逐字釘住，並檢查新的 18 個 id 全部也在 Phase 12 的研究矩陣裡（cell id 不帶預算也不帶 judge，所以主資料集自成一個目錄）。
Phase 15 結束時這個目錄沒有 C-link、E 的 `gmm` 取樣器，也沒有任何網格；它們在 Phase 16 補上（第 22 節）。F0 不在 CIFAR-10 的任何矩陣裡。

### 21.2 三個配方怎麼吃到 Phase 13 的預算與自編碼器

三個配方的預算欄位不在同一個設定區塊：潛空間走共用的 `TrainConfig`（`profile.train.epochs`），VAE 走 `profile.vae_train`，
GAN 走 `profile.gan`（`epochs` 與 `budget_updates`，一個 epoch 是 390 次 G 更新）。`config.cifar10_profile(budget_multiplier)`
把三處一起放大，`cifar10_primary_profile` 沿用，所以標記檔的 `budget_multiplier = 4` 對三者都是 192 個 epoch；測試檢查把 epoch 數
換回 Phase 12 的值之後，三個配方與 Phase 12 逐欄相同。

潛空間的網路由 `registry.build_network` 以基準的 `UNetConfig` 換進出通道為 `profile.ae.z_channels`（標記檔的 12）建出；
訓練與取樣都經 `registry.load_autoencoder` 讀同一個 `checkpoints/ae_s0.pt`（Phase 13 任務 3 訓練、通過 enforced 閘門的那一個），
`scale_factor` 跟著 checkpoint 走。三個種子共用它（§4.8），所以軸向 C 兩列的種子散布不含自編碼器的變異，主表前言寫明。

E 是 §6 的變體：`registry.config_for("cvae_bern_pixel_sigma", profile)` 把似然換成高斯、資料表示法換成灰階，checkpoint 與摘要
用變體自己的名字，摘要在 `results/phase8/ablation/train/`（`registry.train_summary_path`）——在 CIFAR-10 的目錄裡它是主矩陣的格位，
寫進 `results/cells/`，只有訓練摘要的位置沿用變體的規則。

### 21.3 閘門：哪些會擋

這個目錄會擋的仍然只有 Phase 13 重訂的兩個（judge 的門檻、自編碼器的重建 TSTR 差）。G-E(ii) 由 `train_vae.py` 在訓練後計算並寫進
摘要的 `gate`；`enforced` 只對基底模型為真，變體一律只記錄，所以 `cvae_bern_pixel_sigma` 的回傳碼不看閘門。G-F(iii) 由
`train_gan.py` 從 `fd_curve` 的最後 10 個 epoch 算出、寫進摘要的 `fd_stability`，訓練那一次一律回 0，只有 `--gate` 重算時才以
回傳碼表示沒過。G-E(iii)、G-F(i) 與 G-F(ii) 看的是格位的 TRTS 與逐類 coverage，沒有程式去判定，數字在格位的 JSON 裡。
這些門檻都是 MNIST 的值（§5 Phase 8），在 CIFAR-10 上自 Phase 11 起只記錄（§4.9 Phase 15）。

### 21.4 主表的十列：`aggregate.CIFAR10_PRIMARY_CONFIGURATIONS` 與 `CIFAR10_PRIMARY_ROWS`

列組拆成兩個常數。`CIFAR10_PRIMARY_CONFIGURATIONS` 是八個擴散列（基準、B、C、D 各兩列，1000 步在前），列序照軸向排，
所以 C 插在 B 與 D 之間——與矩陣「只往後附加」的順序無關，選格位靠 (模型, 取樣器, 步數, 旋鈕值)。`CIFAR10_PRIMARY_ROWS`
再加 E、F 各一列，是 w_main 那張表的列組；w = 1 那張表只用前者，E、F 不重複（它們的列已經在恆等值上）。
`main_table_rows` 對每一列用該取樣器的旋鈕選格位（`KNOB_BY_SAMPLER`）：擴散列取 w_main，E 取 τ_main、F 取 ψ_main。
列組裡有旋鈕不是 w 的列時，`main_table_body` 的共用前言會說明三個旋鈕不互相比較、家族不配平參數量。

MRD 合併兩張表所有有資料的列（主表十列加 w = 1 的八列，自由度 36，超過 `T_975` 的 20 時取 20 的 t 值，第 14 節第 11 條）；
合併假設各列的種子變異相同，家族的列若變異明顯不同會拉動全表的門檻，解讀時的處理記在 CHANGELOG 的 audit 行。
「軸向 C 的資訊上限」一節只在 `ae_s0.json` 的 `gate.passed` 為假時出現；這個目錄的閘門通過，所以不出現，閘門的數字在
`results/train/ae_s0.json`。

### 21.5 圖與重現

`figures.py` 沒有為這一期改動：它畫輸入齊備的 V 系列，潛空間與 GAN 的 checkpoint、生成集合與快照到位後，它們的圖會自己出現——
潛空間的 V1、V4、V6、V9、V11、V12，GAN 的 V1、V9、V11、V12，四個擴散模型到齊後才畫得出的 V7，以及每一格的 V2
（清單在 `figures/figures_log.json`）。E 的圖不齊：`registry.protocol_cells()` 與 `aggregate.FAMILY_SERIES` 列舉的是基底模型名
`cvae_bern_pixel`，CIFAR-10 的 E 是變體名，所以 V1／V9／V11 沒有 E、F9／F10 沒有 E 的序列（E 的每一格仍有 V2，種子 0 的主值格
也有 V12）；Phase 12 的目錄也是如此，是否補上待作者決定。F1 到 F8 的列組沿用 MNIST 的五個主設定，潛空間那一條畫的是祖先取樣
在 w = 1 與 w_main 的兩個點。以上是 Phase 15 當時的行為：Phase 16 起主資料集目錄的 F 系列改走自己的取樣器協定、F9／F10 讀得到 E
（第 22.2、22.3 節）；E 的 V1／V9／V11 仍然沒有。

`reproduce.sh` 的 `PRIMARY_RUNS` 取代 `PRIMARY_MODELS`：每行「模型 摘要目錄」，六個配方 × 三個種子，`train_one` 依模型名挑
`train.py`、`train_vae.py` 或 `train_gan.py`；`ae` 階段在 `train` 之前，潛空間的網路因此讀得到 `ae_s0.pt`。`matrix` 是 54 格，
已有 JSON 的 36 格被跳過（Phase 16 之後是 156 格，第 22.5 節）。

## 22. Phase 16 的增補：w、步數與旋鈕的網格在新協定下

Phase 16 不訓練任何網路：它在 Phase 13 的執行目錄裡，用 Phase 13–15 的 18 個網路與同一個 `ae_s0`，把那個目錄的矩陣從 54 格補到
156 格。沒有新的常數（plan.md §4.9 Phase 16）；Phase 13–15 的 54 格、MNIST、先導與 Phase 12 的目錄都不動。本節只描述程式行為，
量測值在 `runs/cifar10_primary/results/` 與 CHANGELOG。

### 22.1 矩陣的 156 格：`matrix.build_cifar10_primary_matrix`

102 格接在 Phase 15 的 54 格之後，依序是六段，每段都是「值 × 三個種子」：

| 段 | 格位 | 格數 |
|---|---|---|
| w 網格 | `cfg.w_grid` 去掉 1 與 w_main 剩下的四個值，四個設定的 50 步取樣器（基準、潛空間、DiT 的 DDIM-50，Flow Matching 的 Euler-50），順序是基準、Flow Matching、潛空間、DiT | 48 |
| 步數網格 | `cfg.step_grid` 去掉 50 剩下的 10、20、100 步，基準權重的 DDIM 與 Flow Matching 的 Euler，都在 w_main | 18 |
| E 的 τ 網格 | `cfg.tau_grid` 去掉 τ_main 剩下的四個值，取樣器 `prior` | 12 |
| E 的 `gmm` | τ_main | 3 |
| F 的 ψ 網格 | `cfg.psi_grid` 去掉 ψ_main 剩下的四個值 | 12 |
| C-link | `ae_prior_latent` 的 `prior`、`gauss`、`gmm`，τ_main；種子在外層、取樣器在內層 | 9 |

「去掉」的那些值就是 Phase 13–15 已經有的格位（w = 1 與 w_main、50 步、τ_main、ψ_main），所以沒有任何 id 重複，前 54 個 id 與位置
一個都不動——`run_matrix.py` 跳過已有 JSON 的格位，矩陣只能往後附加（第 20.1 節）。1000 步的取樣器沒有新格位：祖先取樣與 Euler-1000
仍然只有 w = 1 與 w_main 兩個點（§4.9 Phase 13 第 4 點）。補齊之後的 id 集合是 Phase 12 研究矩陣的 150 個 id 加上 Phase 14 的
Euler-1000 六格；順序不同（研究矩陣依家族排，這裡依期別附加），而執行順序就是矩陣順序。

格位的 NFE 由 `Cell.nfe` 算：擴散格位是步數，有 guidance（w ≠ 1）時每一步兩次前向、所以加倍；一次前向的格位是 1，`w` 是 None，
旋鈕由取樣器決定（§4.8）。C-link 沒有自己的網路：`registry.train_summary_path("ae_prior_latent", seed)` 回 None，三個取樣器都用
`ae_s0` 的解碼器，`gauss` 與 `gmm` 是在訓練集的後驗均值上逐類擬合的事後密度（第 16.4 節），`prior` 是無條件取樣——它的格位
`tstr`、`trts` 是 null，逐類的 PRDC 以 judge 對生成影像的預測分類（`labels_source = judge`）。`tests/test_phase16_grids.py` 把前 54
個 id 與新的 102 個 id 逐字釘住，並檢查上述的集合關係與 NFE。

### 22.2 F 系列的五個主設定：`aggregate.main_configurations`

F1、F4、F5、F7、F8 與 F9／F10 的擴散曲線原本都讀 `MAIN_CONFIGURATIONS`——MNIST 的五個主設定，潛空間與 DiT 是祖先取樣 1000 步。
CIFAR-10 的 w 網格走 50 步的確定性取樣器，祖先取樣只有兩個點，照舊畫的話潛空間與 DiT 的 w 網格一格都進不了圖。所以
`main_configurations()` 在主資料集目錄（`is_primary_directory()`：標記檔 `dataset = cifar10` 且 `study = primary`）回
`CIFAR10_PRIMARY_MAIN_CONFIGURATIONS`：基準的祖先取樣 1000 步（兩個點，是 w 曲線與 1000 步取樣器之間的橋），加上 A 的 DDIM-50、
B 的 Euler-50、潛空間的 DDIM-50 與 DiT 的 DDIM-50——後四條與 `registry.protocol_cells()` 的協定取樣器相同。標籤帶取樣器
（`C: latent ddim50`），`SERIES_STYLE` 讓同一個設定沿用原來的顏色與標記。其餘目錄回 `MAIN_CONFIGURATIONS`，行為與輸出不變
（§4.10：Phase 11、12 的目錄維持產生它們時的行為；測試檢查）。

改用它的呼叫點是 `group_by_configuration`（F1、F5、F8）、`make_f4`、`make_f7` 與 `family_series`（F9、F10）。F2 與 F3 不經它：
`make_f2` 的兩個步數家族寫在函式裡（基準權重的 DDIM、Flow Matching 的 Euler），`family_curve` 收那個取樣器在 w_main 上的所有步數，
所以 Euler 那條線自己延伸到 Phase 14 的 1000 步，祖先取樣是水平參考線；`make_f3` 用 `configuration_points`，w_main 上每個
（模型, 取樣器, 步數）一點，步數網格的格位到位後自己出現。F6（訓練損失）不讀格位。

### 22.3 F9／F10 的家族序列與圖說：`family_series_table`、`protocol_caption`

`FAMILY_SERIES` 列舉的 E 是基底模型名 `cvae_bern_pixel`，CIFAR-10 的 E 是變體 `cvae_bern_pixel_sigma`（第 21.2 節），照舊讀的話
F9／F10 找不到 E 的任何格位。`family_series_table()` 在主資料集目錄把那兩條序列（`prior` 沿 τ、`gmm` 一點）對到
`CIFAR10_E_MODEL`，其餘條目不變；其餘目錄回 `FAMILY_SERIES` 本身，所以 Phase 12 的目錄仍然畫不出 E。沒有格位的序列不畫
（CIFAR-10 沒有 F0），`_series_point` 對 TSTR 缺值的組回 None，所以無條件的 C-link `prior` 不在這兩張圖上。

`protocol_caption()` 在主資料集目錄回一句點名取樣器的話（哪幾條線是 DDIM-50、哪一條是 Euler-50、baseline 那條只有兩個點），接在
F1 與 F9 的圖說裡；其餘目錄回空字串，圖說逐字不變。F9 的圖說在主資料集目錄不提 F0。

### 22.4 主表不變

`main_table_rows` 選格位靠（模型, 取樣器, 步數, 旋鈕值）：`CIFAR10_PRIMARY_ROWS` 的十列取 w_main、τ_main、ψ_main，w = 1 那張表的
八列取 w = 1。網格的格位旋鈕值或步數都不在其中，所以一格都不進主表，MRD 合併的仍是那十八列、自由度 36（第 21.4 節）。
E 的 `gmm` 與 C-link 沒有列。`tests/test_phase16_grids.py` 用合成的 156 格檢查這一點。

### 22.5 圖與重現

`figures.py` 沒有為這一期改動。V2 每格一張，跟著矩陣長到 156 張；V12 畫每個旋鈕主值、種子 0 的格位，步數網格、Euler 的各個步數、
E 的 `gmm` 與 C-link 三個取樣器到位後各多一張；`ae_prior_latent` 在登錄表裡有協定格位（`gmm`），所以 V1、V3 與 V11 多出 C-link。
E 的 V1／V9／V11 仍然沒有，原因與第 21.5 節相同（`registry.protocol_cells()` 用基底模型名），這一期沒有動它。

`reproduce.sh --dataset cifar10_primary` 的階段不變：`PRIMARY_RUNS` 仍是六個配方 × 三個種子，`matrix` 是 156 格、已有 JSON 的
跳過。`--dry-run` 的 `train` 階段估時加總每個模型三個種子的訓練摘要；摘要路徑是 None 的模型（C-link，以種子 0 的路徑判斷）略過。

## 23. Phase 17 的增補：軸向 B 的積分器、變因的組合、DiT 的引導分支

Phase 17 在 Phase 13 的執行目錄裡做三個後續實驗（plan.md §1.2、§4.7 第 9 項、§4.9 Phase 17、§5 Phase 17）：A 在 Flow Matching 的
權重上加兩個二階積分器，不訓練；B 訓練三個同時換兩個或三個變因的潛空間配方，各三個種子；C 用基準與 DiT 的既有權重診斷兩個引導分支，
不訓練、不進矩陣。主資料集的矩陣由 156 格長到 246 格，主表仍是十列。MNIST、先導與 Phase 12 的目錄都不動。本節只描述程式行為，
量測值在 `runs/cifar10_primary/results/`，解讀在 CHANGELOG `2026-10-06-02` 到 `-10`。

### 23.1 兩個二階取樣器：`flow.heun_sample` 與 `flow.midpoint_sample`

兩者的介面與 `euler_sample` 完全相同（`x_init`、`on_step`，generator 只用來抽 x_0），每一步都呼叫網路兩次，所以 N 步是 2N 次、
與 Euler 的 2N 步等量。`matrix.MODEL_CALLS_PER_STEP = {"heun": 2, "midpoint": 2}`，`Cell.nfe` 是步數 × 每步呼叫次數 × 引導倍數；
它是 NFE 的唯一來源，`run_matrix.py --dry-run` 的估時與格位的 `efficiency.nfe` 都由它來。`registry.diffusion_sampler` 各多一個分支，
`fm_unet_pixel` 的 spec 列出三個取樣器；`sample.py` 拒絕模型的 spec 沒列的取樣器（原本 ε 模型配 `euler` 會把 ε 當速度去積分）。

兩者的差別只有第二次取速度的位置：Heun 在每一步的**末端**（t_k + h），中點法在**中間**（t_k + h/2）。這個差別在路徑的終點
決定一切。沿著路徑，速度場是 `(D(x, t) − x)/(1 − t)`（D 是去噪後的影像），對 x 的依賴隨 1/(1 − t) 變硬。Heun 最後一步的預測點已經是
去噪後的影像，網路在 (x̃, t = 1) 回傳的接近 x̃，而不是軌跡的斜率；與起點的斜率取平均之後，最後的影像裡留下一部分初始雜訊，
大小與步長成正比。中點法最大的 t 是 1 − h/2，不碰 t = 1；對「殘留雜訊隨 1 − t 線性衰減」這個模型，它與 Euler 一樣恰好落在去噪後的影像上。
`tests/test_flow.py::test_the_end_of_the_path_is_stiff_and_only_heun_evaluates_there` 把這件事寫成已知答案：理想速度場下 Euler 與中點法
得到 D，Heun 得到 D + (h/2)·x_0。計畫原本只訂了 Heun，並誤以為 t = 1 沒有問題；中點法是 plan.md 寫明的備案，Heun 的格位照原樣保留。

### 23.2 矩陣的 246 格：`matrix.build_cifar10_primary_matrix`

156 格之後依序接三段，每一段一個函式，前面的 id 與位置都不動：

1. `_phase17_integrator_cells`：`fm_unet_pixel-heun{5,10,25,50}-w2.0`（步數是 `step_grid` 各值的一半，所以 NFE 與既有的 Euler、DDIM
   步數格位相同），再接 w = 1 的對照 `ddpm_unet_pixel-ddim10`、`fm_unet_pixel-euler10`、`fm_unet_pixel-heun5`；各三個種子，21 格。
2. `_phase17_combination_cells`：三個組合配方各在 50 步的確定性取樣器上掃 `w_grid` 六個值、三個種子，54 格。1000 步的取樣器不跑
   （§4.9 Phase 17 第 2 點）。
3. `_phase17_midpoint_cells`：`fm_unet_pixel-midpoint{5,10,25,50}-w2.0` 與 `midpoint5-w1.0`，15 格。排在最後是因為它核准時
   前面的格位已經有了位置。

### 23.3 組合配方怎麼登記：自己的表、`ModelSpec.backbone`

`matrix.COMBINATION_MODELS = ("fm_unet_latent", "ddpm_dit_latent", "fm_dit_latent")` 與 `COMBINATION_AXIS_BY_MODEL_SAMPLER`
（軸向 BC、CD、BCD）自成兩張表。`known_models()`、`base_model()`、`axis_of()` 讀每一張表；`MODELS`、`DIFFUSION_MODELS` 與原本的
軸向表不動，所以 MNIST 的 153 格與消融 72 格、`registry.trained_recipes()` 的 30 個配方、`protocol_cells()`、`flow_models()`、
F6 的四個面板與 V1、V3、V4、V6、V7、V9、V11 都看不到這三個配方（`tests/test_figures.py` 把軸向表裡配 `euler` 的模型釘成等於
`FLOW_MODELS`，這也是軸向不能併進原表的原因）。它們會自動出現的地方只有依格位 JSON 畫的那幾樣：V2、V12、格位瀏覽器，以及 F3
（它照定義替每個 `w_main` 的設定畫一點）。

`registry.ModelSpec` 多一個有預設值的欄位 `backbone`（`unet`／`dit`，非擴散家族是 None），三個新 spec 放在 `_COMBINATION_SPECS`。
要建哪個網路、用哪個損失，一律問 spec，不比對名字——原本的寫法在新名字上會安靜地做錯兩件事：

- `build_network` 以 `base_model(name) == "ddpm_dit_pixel"` 判斷骨幹，`ddpm_dit_latent` 會落到潛空間 U-Net 那一支。現在看
  `spec.backbone`；潛空間 DiT 的設定由 `latent_dit_config(profile)` 推導（DiT 的設定原樣，只換成潛碼的形狀與
  `config.LATENT_DIT_PATCH_SIZE = 1`），而且在 `build_network` 裡面推導，不依賴呼叫端先過 `config_for`。這一點要緊：patch 1 的
  潛空間 DiT 與像素 DiT 每一個權重的形狀都相同（token 維度都是 12，位置嵌入不存檔），建成像素的網路再載入潛空間的權重，
  `load_state_dict` 不會報錯。測試因此檢查建出來的網路的形狀設定與 token 數，而不只是權重形狀。
- `training_loss_fn` 的 `space == "latent"` 原本排在速度目標之前，`fm_*_latent` 會用 ε 損失訓練、再被當成速度場去積分。現在潛空間的
  分支裡再依目標分流：速度模型用一個丟掉 schedule 位置的轉接函式把 `flow_loss` 交給 `latent.latent_loss_fn`（後者沒有改），
  編碼、丟標籤、抽樣的順序與潛空間的 ε 模型相同。

`config_for` 對潛空間 DiT 回傳 `dit` 區塊已換掉的 profile，格位與訓練摘要的 `metadata.config.dit` 因此自己寫明 patch 與形狀。
`train.py` 接受這三個名字，但在主資料集目錄以外直接以非零結束（冒煙除外），免得別的目錄多出追蹤中的訓練摘要。

### 23.4 分支診斷：`cfg.BranchSwap`、`eval/guidance_branches.py`、`scripts/dit_guidance.py`

`BranchSwap(cond_model, uncond_model)` 滿足取樣器對模型的介面：標籤是 null token 的列交給無條件網路，其餘交給條件網路。
`guided_prediction` 與取樣器沒有改；每個網路只看到屬於它的那幾列。它是診斷用的構造，不是模型，不進登錄表與矩陣。

`eval/guidance_branches.py` 放定義，不碰 GPU 也不讀檔，腳本與 `aggregate.py` 共用：

- `swap_sets()` 的 24 組：先 12 組對照（同骨幹、無條件分支取下一個種子），再 12 組跨骨幹。集合的 id 是
  `swap_{cond}{i}_{uncond}{j}-ddim50-w{w}`；初始雜訊用條件網路的 `gen_seed`，所以每一組與條件網路自己的純格位逐張配對。
- `GramAccumulator`：一組向量兩兩的內積（每維平均、對影像平均），用 float64 累計。`difference_power` 與 `guidance_inner` 由矩陣算回
  任兩個向量之差的大小與兩個引導向量的內積——引導向量就是一個條件預測減一個無條件預測，所以任何一種配對的引導向量都在這個矩陣裡。
- 判讀：`placement`（λ，0 像純 U-Net、1 像純 DiT，以條件網路的純格位為起點）、`controls_valid`（對照的 λ 平均要留在自己那一端的
  1/3 以內）、`attribution`、`leverage(w) = (w − 1)/(2w − 1)`。門檻只在這個模組出現一次。

`scripts/dit_guidance.py` 比照 `rescore.py` 與 `train_cost.py`（`--list`、`--dry-run`、`--run`、`--missing`、`--filter`、`--smoke`）。
37 個單位依序是：`branches-real`（真實測試影像加噪後的點）、12 份 `branches-trajectory_…`（每個網路自己的 DDIM-50 軌跡上的點，
六個網路對同一個狀態各算兩個分支）、12 組對照、12 組跨骨幹。每個單位開跑前重看一次有效性：跨骨幹的集合在對照沒齊時等、
對照沒通過時不跑，而且不算缺。集合存在 `generated/phase17/`，評分用 `tstr`、`trts`、`report.feature_metrics`（不含記憶化，
那一塊需要矩陣格位），紀錄寫到 `results/phase17/dit_guidance/{branches,swaps}/`，永不覆寫。

### 23.5 三張表與 F12 到 F14：`scripts/aggregate.py` 的 Phase 17 那一節

全部只在主資料集目錄、輸入齊備時產生，其他目錄的輸出因此不變。產生函式定義在 `F_SERIES` 建立之後，所以在那一節的結尾才接上去。

- `contrast_threshold(std, n, dof, weights)` 是 §4.7 第 9 項的通式 t(0.975, dof)·s·√(Σc²/n)；Σc² = 2 時等於既有的
  `minimum_resolvable_difference`。`pooled_std` 合併幾組數值的標準差。
- 積分器：`integrator_groups` 只留有二階取樣器格位的 NFE；`integrator_comparison` 對一個二階取樣器算配對差與門檻，標準差只合併
  DDIM、Euler 與它自己的那幾組，所以每個二階取樣器各自判讀；`write_integrator_tables` 寫 `integrator.{md,csv}`，結局是「部分」時
  另外印出方向；`make_f12` 畫四個取樣器對 NFE。
- 組合：`combination_corners` 由 spec 的（目標, 骨幹, 空間）得到七個角；`combination_contrasts` 只列每個角都存在的對比（九個單一效果、
  三個交互作用、一個五個角的殘差）；`write_combination_tables` 寫 `combinations.{md,csv}`，表頭是五條但書；`make_f13` 畫 w 曲線與
  交互作用對門檻。
- 引導分支：`branch_statistics` 把一份內積紀錄變成每個時間步的導出量；`guidance_summary` 算每個 w 的 λ、有效性、歸因與跨網路配對的
  代價，以及 DiT 的每個格位相當於 U-Net 曲線上的哪個 w（由既有格位內插）；`write_dit_guidance_tables` 寫 `dit_guidance.{md,csv}`；
  `make_f14` 畫四格。
- 檢視頁：`axis_groups()` 在主資料集目錄多三個組合軸向（直接加進 `AXIS_GROUPS` 會讓 MNIST 的頁多出「尚未開始」的軸向）；
  `phase17_table_section` 把三張表各放一節，檔案不存在就不出現。主表與 F1、F2、F4 到 F11 的選格邏輯沒有動。

### 23.6 圖與重現

`figures.py` 多一張 V13（`branch_swap.png`）：每個 w、每個骨幹取種子 0 當條件網路，把它的純格位、對照與跨骨幹的交換並排；
三者同一批初始雜訊，全部取自已存的集合，不取樣。V13 只在主資料集目錄的圖號清單裡（`PRIMARY_ONLY_FIGURES`），其他目錄的 log 不會
多出一個空的 V13。V2 跟著矩陣長到 246 張，V12 多出 Phase 17 在 `w_main`、種子 0 的格位。

`reproduce.sh --dataset cifar10_primary`：`PRIMARY_RUNS` 依矩陣首次出現的順序多三行（27 個網路），階段清單改用
`PRIMARY_STAGES`，在 `matrix` 之後多一個 `diagnostics`（`dit_guidance.py --run`）；另外兩個 CIFAR-10 目錄仍是七個階段。

## 24. Phase 18 的增補：同階的取樣器、潛空間 DiT 的兩個對照、引導向量的診斷

Phase 18 在 Phase 13 的執行目錄裡做 Phase 17 留下的三個後續實驗（plan.md §1.2、§4.7 第 10 項、§4.9 Phase 18、§5 Phase 18）：
A 在基準的權重上加三個取樣器，讓「網路、積分器的階數、取樣時走的訊雜比」各有一對只差那一項的設定，不訓練；B 訓練 patch 2 的潛空間 DiT
（三個種子），並把種子 0 的潛空間 U-Net 與潛空間 DiT 續訓到兩倍預算；C 用基準與 DiT 的既有權重診斷引導向量，不訓練、不進矩陣。
主資料集的矩陣由 246 格長到 301 格，主表仍是十列。MNIST、先導與 Phase 12 的目錄都不動。本節只描述程式行為，
量測值在 `runs/cifar10_primary/results/`，解讀在 CHANGELOG `2026-10-06-12` 與 `2026-10-07-01` 到 `-11`。

### 24.1 三個取樣器：`ddim.ddim_midpoint_sample`、`ddim.flow_grid_timesteps`

出發點是一個恆等式：η = 0 的 DDIM 在變數 (u = x/√ᾱ, s = √(1−ᾱ)/√ᾱ) 裡就是 Euler 的一步；Flow Matching 的 Euler 在線性路徑上
換成同一組變數，是同一個更新式。所以 Phase 17 比的「Flow Matching 的中點法對 DDIM」同時差了三件事——網路、階數、取樣時走過的
訊雜比——三個新取樣器把它們拆開，全部跑在 `ddpm_unet_pixel` 的權重上（軸向 A）：

- `ddimmid`：(u, s) 裡的顯式中點法。N 步涵蓋 DDIM-2N 的 2N 個移動、兩兩一組；第二次取值的節點是這一步裡 s 最接近中點的整數時間步。
- `ddimflow`：DDIM 走 Flow Matching 均勻時間格點對應的訊雜比。`ddim_sample` 多一個選用的 `timesteps`，不給時與原來逐位元相同。
- `midflow`：同一組格點上、以 Flow Matching 的時間為變數的中點法。

實作上三件事要緊：

**網路只在整數時間步上被呼叫。** 雜訊水準用 `NoiseLevel(alpha, sigma)` 表示，`noise_levels(schedule)` 讀的就是 `ddim_sample` 讀的那個
`alphas_cumprod`。節點取「最接近中點的整數時間步」（`_nearest`，平手取較大的時間步），係數由那個時間步的雜訊水準精確算。
試過另一種寫法——把 ε 網路包成速度場、交給 `flow.midpoint_sample`——狀態實際的訊雜比與告訴網路的時間步會差到半格。

**節點不在正中間，權重跟著改。** 節點落在這一步的 c 處時，兩個斜率的權重是 (1 − 1/(2c), 1/(2c))（`second_order_weights`）；
c = 1/2 才是 (0, 1)。沿用 (0, 1) 而節點不在中點，方法就只剩一階。

**節點不放在低雜訊端。** 速度場在 s → 0 時變硬，而網路在那裡認不出剩下的雜訊；Phase 17 的 Heun 就是在終點取值才留下雜訊的。
`midpoint_plan` 讓每一步的節點嚴格落在這一步裡面，最後一步由倒數第二個起點直接走到 ᾱ = 1，節點帶著起點一半左右的雜訊。
2N ≥ T 時（節點只剩 t = 0 可選）直接報錯。`tests/test_phase18_samplers.py` 把「低雜訊端只認得出一部分雜訊」的模型寫成已知答案：
節點放在 t = 0 的寫法留下雜訊，`ddimmid` 不留——這一條就是 Heun 那次沒有的檢查。

`midpoint_integrate` 是核心：它只收 (起點的鍵, 起點, 節點的鍵, 節點, 終點) 的清單與一個 `predict(x, 鍵)`，不知道排程也不知道時間步。
`ddim_midpoint_sample` 給它整數時間步，測試給它理想化的雜訊水準，所以「在均勻的 Flow Matching 時間上與 `flow.midpoint_sample`
相同」這類恆等式可以直接對它測。`matrix.MODEL_CALLS_PER_STEP` 多 `ddimmid` 與 `midflow`（每步兩次），三個取樣器都進
`AXIS_BY_MODEL_SAMPLER`（`tests/test_registry.py` 要求 spec 的取樣器與這張表一致）。

### 24.2 實作的檢核：`eval/sampler_check.py`、`scripts/sampler_check.py`

三個取樣器的格位開跑之前先過三條判準（plan.md §4.9）：相鄰像素差不高於參考解的 1.02 倍、與參考解的差裡初始雜訊的係數不高於 +0.01、
二階的誤差低於同格點同呼叫次數的一階。參考解是 `ddimmid` 的 100 步。這三條是針對「終點留下雜訊」訂的：那種樣本的誤差可以很小，
所以量的是誤差的樣子，不只是大小。

要檢的情形由矩陣推出來（`cases`：三個取樣器在格位裡出現過的每一個步數，各配兩個 w），不另外抄一份步數。取樣走
`registry.diffusion_sampler`，與格位同一條路。每個情形都用同一個種子重開 generator：兩個取樣函式抽初始雜訊的那一行相同，
所以初始雜訊相同，`run_check` 自己再抽一次就是同一個張量（測試用 ε 預測為零的假模型確認樣本與它逐像素成正比）。
紀錄寫到 `results/phase18/sampler_check.json`，已經存在就在載入網路之前拒絕；有情形不過就以非零結束，`reproduce.sh` 會停在矩陣階段之前。

這支腳本是任務 2 之後才補的：計畫寫了判準、也寫了「先做檢核」，但寫程式的那個任務沒有把「跑它的程式」列進交付。
規劃時的數字來自唯讀的原型，不是提交的實作。

### 24.3 矩陣的 301 格：`matrix.build_cifar10_primary_matrix`

246 格之後接兩段，前面的 id 與位置都不動：

1. `_phase18_integrator_cells`（33 格）：`ddimmid` 在 5、10、25、50 步與主值，`ddimflow` 在 10、20 步，`midflow` 在 5、10 步，
   再接三個取樣器在 w = 1 的最少 NFE 那一點；各三個種子。flow 格點只跑 NFE 最少的兩個點，那是幾個設定分得開的地方。
2. `_phase18_latent_dit_cells`（22 格）：兩個預算探針各在 DDIM-50 的 w = 1 與主值、種子 0；patch 2 在 `w_grid` 六個值、三個種子。

### 24.4 主資料集目錄的變體：`PRIMARY_VARIANTS`、`registry.dit_config_for`、`train.plan_continuation`

`matrix.PRIMARY_VARIANTS` 是第三張變體表（前兩張是 MNIST 的 `VARIANTS` 與先導的 `PILOT_VARIANTS`），併進 `ALL_VARIANTS`：
`ddpm_unet_latent_b8`、`ddpm_dit_latent_b8` 覆寫 `train.epochs` 並指名接著誰訓練，`ddpm_dit_latent_p2` 覆寫 `dit.patch_size`。
三個的基底都是 Phase 17 的組合配方，原本的登錄表在這種變體上有三處會出錯，而且有兩處是安靜的：

- `registry.spec` 只在基本的 spec 表找基底，直接報錯——這一處會被看到。
- `config_for` 對這種變體不會換上潛空間 DiT 的設定；`build_network` 則每次都重新推導潛空間的設定，把 patch 設回 1。
  兩處合起來，`ddpm_dit_latent_p2` 會建出一個 patch 1 的網路，訓練、取樣、評估都照常跑完。現在由 `dit_config_for(name, profile)`
  一處決定：先換成潛碼的形狀與 patch 1，再套變體對 `dit` 區塊的覆寫；對已經過 `config_for` 的 profile 再算一次結果相同。
  測試釘住建出來的網路的 patch、token 數與參數量，而不只是「建得起來」。

`scripts/train.py` 的續訓判斷原本只讀 `PILOT_VARIANTS`：把新名字加進 `choices` 而不改它，兩個探針會被當成一般模型、
用自己的種子從頭訓練兩倍的 epoch，摘要看起來完全正常。現在讀 `ALL_VARIANTS`，判斷抽成 `plan_continuation` 並移到載入資料之前；
有 `resume_from` 的變體沒有「從頭訓練」這條路——自己已經有續跑點卻沒加 `--resume` 時直接拒絕。`reproduce.sh` 的訓練清單每一行
原本都跑三個種子，探針另列 `PRIMARY_SEED0_ONLY`（測試把它對矩陣釘住）。

`aggregate.study_budget_mismatch` 原本拿每一格記的 epoch 數與目錄的預算比，探針的格位記的是兩倍，主表會整個拒絕產生。
改成與那個模型自己該有的預算（`registry.config_for`）比：記成一倍的探針、或記成兩倍的一般格位仍然被擋下。

### 24.5 引導向量的診斷：`cfg.GuidanceTransplant`、`eval/guidance_vector.py`、`scripts/dit_guidance.py`

`GuidanceTransplant(base, guide, w, active=None)` 回傳 base 的條件預測加上 (w − 1) 倍「guide 的條件預測減 guide 的無條件預測」。
它與 Phase 17 的 `BranchSwap` 差在一件事：引導向量是同一個網路的兩個分支之差，兩個網路之間共同的偏移不在裡面。
在 guide 的兩個分支加上同一個張量，移植的輸出不變，交換的會變——測試就是這樣寫的。

**它回傳的已經是引導後的預測。** `generate_set` 會把集合的 w 交給取樣器；照 `swap_sampler` 的寫法把 w 轉傳給 `ddim_sample`，
得到的是在引導過的預測上再引導一次，沒有任何錯誤訊息。所以包裝看到 null 標籤的列就報錯，`guided_sampler` 交給 `ddim_sample` 的 w
一律是 1，傳進來的 w 只用來核對。時間窗（`active`）只看時間步、不數呼叫次數。base 與 guide 是同一個網路時共用條件預測，
算式與 `guided_prediction` 逐項相同；`dit_guidance.py --check` 拿它對已存的格位（同一個網路的移植、整段都開的時間窗對主值的格位，
整段都關的時間窗對 w = 1 的格位），一批影像要逐像素重現。

**量尺讀的是位置。** 兩個生成集合在 judge 特徵空間裡的 FD 是平方距離：正中間的集合到兩端都是軸的四分之一。
`guidance_vector.axis_position` 由三個 FD 用餘弦定理算一組在「引導軸」（條件網路 w = 1 的格位到它在同一個 w 的格位）上的位置與離軸量；
被推動的距離是 FD 的平方根。規劃這一期時我把集合之間的 FD 當線性距離讀，對作者說了一句錯的話（CHANGELOG `2026-10-06-12`）；
`tests/test_guidance_vector.py::test_the_midpoint_of_the_axis_reads_one_half` 把那個讀法會出錯的例子釘成已知答案。

**單位與閘門。** Phase 17 的單位是 `branch_units`，Phase 18 的 29 個是 `vector_units`，依執行順序排：既有集合的補記、類別掃描、
移植（對照在前）、時間窗、時間窗集合之間的距離。`Gate` 由已有的紀錄算：移植與時間窗先看前提（兩個純模型被推動的距離分得開，
由補記算），跨骨幹的移植再看兩組對照的有效性；`do_run` 在每個單位開跑前重算一次。依規則不跑的單位不算缺，`--missing` 不印它們。
補記（`distances/stored.json`）同時重算每個已存集合對真實資料的 FD，與它的紀錄對不上就整份拒絕：磁碟上的集合可能被別的執行換掉。

**類別掃描。** 不取樣：在同一批狀態上讓每個網路算十個類別的條件預測與一個無條件預測（`SweepAccumulator`）。無條件預測投影到
類別預測的仿射包；引導向量拆成包內（落在類別預測之差張成的方向上）與包外兩份，是同一個正交投影的兩半，能量恰好相加。
兩個數值上的細節是測試與複核各抓到一個的：十個類別預測完全相同時，它們的差只剩捨入誤差，只用「相對於最大特徵值」的判準會留下
一個假的方向，所以多一道相對於預測長度的下限；包內原本寫成「條件預測減投影」，有方向被丟掉時與包外不正交，改成兩個點投影到同一個包
再相減。軌跡上的掃描用與 Phase 17 分支紀錄相同的種子鍵，兩份紀錄描述的是同一批狀態，引導向量的能量可以互相核對。

### 24.6 三張表與 F15 到 F17：`scripts/aggregate.py` 的 Phase 18 那一節

三張表與三張圖只在主資料集目錄產生，輸入不齊就各自跳過。判讀規則都在格位與集合產生之前寫進 plan.md。

- `integrator_factors`（`factor_summary`）：六個設定在每個 NFE 上的數字，網路、階數、離散化三種對比與門檻，以及 Phase 17 那個差沿
  兩條路徑的拆法。同權重、同初始雜訊的對比用逐種子的配對差，兩個網路之間的用 MRD。
- `latent_dit_controls`（`budget_probe_summary`、`patch_summary`）：探針是「續訓後減續訓前」，門檻借用原配方三個種子的離散；
  patch 2 只在 patch 1 對潛空間 U-Net 有優勢的 w 上判讀。
- `guidance_vector`（`vector_summary`、`sweep_statistics`）：量尺的基準與前提、Phase 17 的交換集合在軸上的位置、移植的 φ 與歸因、
  時間窗的 ψ 與結局、類別掃描。超過一半的集合離軸時，那一族的 φ 或 ψ 連同標籤都不寫，md 與 csv 相同；含非有限值的集合有自己的說法，
  不寫成「還沒有齊」。`dit_guidance.md` 多一節（`swap_ruler_section`），沒有補記時那張表逐位元不變，它的 csv 始終不動。

t 分位數表 `T_975` 搬到 `genlab.utils`：診斷腳本的前提與彙整的門檻要用同一份。

### 24.7 圖與重現

`figures.py` 多 V14（移植與時間窗的樣本，取自已存的集合，只屬於主資料集目錄）。`reproduce.sh --dataset cifar10_primary` 的矩陣階段
在紀錄不存在時先跑 `sampler_check.py`；diagnostics 階段先 `dit_guidance.py --check` 再 `--run`，一次跑完兩期的單位。
追蹤的 PNG 上限在這個目錄是 60 MB。

### 24.8 這一期留下來的做法

1. **平方的量先換成線性尺度或位置再比。** FD、能量、變異數都是；「到兩邊都很近」可能只是「在正中間」。
2. **要對作者說「先前的結論不成立」之前，先讓一個沒看過思路的複核看過。** 這一期兩次都是複核改掉了結論或程式。
3. **回傳「已經處理過的東西」的包裝，要在被再處理一次時報錯。** 不然錯的結果與對的結果長得一樣。
4. **計畫裡每一句「先做某個檢核」都要對到一支提交的程式。** 這一期的實作檢核差一點是用暫存的原型做的。
5. **斷言要能失敗。** 複核指出三條必然成立或被別的條件決定的斷言；改寫的原則是讓被測的那條規則成為唯一能解釋結果的原因。
6. **極限情形用構造的輸入測。** 「十個預測完全相同」「有方向被丟掉」都不會在隨機輸入裡出現，而兩處都藏著缺陷。
