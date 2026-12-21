# genlab 程式細節與訓練流程

本文件走讀倉庫目前（Phase 18 定案之後）的每一個模組與腳本：登錄表裡的每一個模型（四個擴散設定、VAE 與兩代 GAN、
自編碼器加先驗、三個變因組合與各期的變體）怎麼建、怎麼訓練、用哪些取樣器取樣、怎麼被評估成矩陣格位；兩個資料集
（倉庫根目錄的 MNIST 與 `runs/` 下三個 CIFAR-10 執行目錄）怎麼由工作目錄的標記檔分開；以及矩陣之外的參考值、穩健性、
訓練成本與診斷腳本、表與圖、測試。第 1 到 15 節描述現在的程式；第 16 節是各 Phase 新增了什麼的簡表，指回正文的小節。
它與其他三份文件的分工：

| 文件 | 角色 |
|---|---|
| `plan.md` | 規範：協定常數、實驗矩陣、phase 與驗收條件。本文件引用它的章節（§x.y）時指的都是 plan.md。 |
| `README.md` | 使用說明：指令、主表、復現指南。 |
| `CHANGELOG.md` | 唯一的紀錄：每個數字怎麼來、當時怎麼解讀、計畫沉默處的決定。 |
| 本文件 | 程式怎麼寫：每個檔案做什麼、關鍵公式在哪一行、訓練迴圈的每一步順序。 |

本文件只描述程式行為與協定常數，不引用任何量測結果；量測值一律指向 `results/` 下的
JSON 或 CHANGELOG 的條目。凡程式與 plan.md 或 docstring 有出入，以程式為準，並在
第 14 節集中列出。散文為繁體中文，識別字、旗標與 JSON 鍵保留英文（§2.2 第 2 條）。

建議閱讀順序：先看第 1 節的全景、資料流與模型登錄表，再依「設定 → 資料 → 種子 → 網路 → 擴散數學 →
訓練 → 生成 → 評估」的順序讀；第 10 到 13 節是參考值、矩陣與編排、表與圖、測試，第 15 節是速查附錄。
文中的「MNIST」指倉庫根目錄，「主資料集目錄」指 `runs/cifar10_primary/`（Phase 13 起 CIFAR-10 當主資料集的那一個）。

---

## 1. 全景

### 1.1 目錄與模組職責

```
src/genlab/
  config.py            協定常數主要的定義點；各 dataclass、Profile、smoke profile、執行目錄的標記檔與 CIFAR-10 的三種 profile
  data.py              MNIST 與 CIFAR-10 載入、[-1, 1] 與 uint8 互換、類別平衡子集、批次迭代
  utils.py             目錄常數、執行環境、derive_seed、metadata 區塊、JSON 讀寫、ClipStats、計時、T_975 表
  matrix.py            模型名與取樣器名、軸向表、變體表、cell id 文法、全部推導種子、五個矩陣（MNIST 主矩陣與消融、CIFAR-10 三個目錄）
  registry.py          模型登錄表：每個模型怎麼建、載入、取樣、轉成像素、量 FLOPs（第 1.5 節）
  training.py          擴散網路與 VAE 共用的訓練迴圈（AdamW、EMA、checkpoint、續跑、快照鉤子、預算探針的接續）
  training_gan.py      GAN 的訓練迴圈：兩個最佳化器、n_dis、生成器 EMA、FD 探針、standing statistics
  generate.py          一個格位的生成集合：批次取樣、clamp 與 uint8 量化、sidecar JSON
  nn/
    embeddings.py      正弦時間步嵌入、類別嵌入（含 null token）、2-D sin-cos 位置嵌入
    blocks.py          U-Net 元件：GroupNorm、條件殘差區塊、顯式注意力、上下採樣
    unet.py            U-Net（像素與潛空間的 U-Net 配方共用）
    dit.py             DiT：patchify、adaLN-Zero、顯式注意力、unpatchify（像素與潛空間的 DiT 配方共用）
    autoencoder.py     KL 正規化自編碼器（潛空間配方的第一階段，也是 C-link 的解碼器）
    classifier.py      分類器 CNN：judge、TSTR 分類器、FD/PRDC 的特徵空間
    vae.py             類別條件的卷積 VAE（設定 E）
    gan.py             DCGAN 尺度的條件 GAN（設定 F）與 2014 年的 MLP GAN（F0）、自寫的 spectral norm
  diffusion/
    schedule.py        線性 β 排程與所有預算量、q_sample、後驗係數
    cfg.py             classifier-free guidance：guided_prediction、drop_labels，以及兩個診斷用的包裝 BranchSwap、GuidanceTransplant
    ddpm.py            ε 預測損失、祖先取樣
    ddim.py            DDIM 子序列、係數、確定性取樣；flow 格點與 ε 模型的中點法（ddimflow、ddimmid、midflow）
    flow.py            Flow Matching 損失；Euler、Heun、中點法三個取樣器
    latent.py          LatentWrapper、latent_loss_fn（潛空間配方）
  baselines/
    samplers.py        一次前向的取樣器：direct、prior、gauss、gmm
    density.py         逐類全共變異高斯與對角 GMM 的 EM
    vae.py             資料表示法、似然（Bernoulli、continuous Bernoulli、高斯）、ELBO、IWAE、閘門 G-E(ii) 的統計量
    gan.py             GAN 的損失、正則、學習率與動量排程、閘門 G-F(iii) 的統計量
  eval/
    classifier_metrics.py  train_classifier、tstr、trts、load_judge
    feature_metrics.py     feature_stats、frechet_distance、knn_radius、prdc、prdc_per_class
    memorization.py        nearest_neighbour、calibrate、memorization_report
    efficiency.py          parameter_count、推論與訓練的 FLOPs、efficiency_report
    report.py              CELL_KEYS、evaluate_generated_set、build_cell_report
    feature_spaces.py      穩健性的五個特徵空間（第 9.7 節）
    sampler_check.py       Phase 18 三個取樣器的實作檢核：情形與三條判準（第 9.9 節）
    guidance_branches.py   引導分支診斷的集合、內積紀錄與判讀規則（第 9.10 節）
    guidance_vector.py     引導向量診斷的集合、量尺與判讀規則（第 9.10 節）
scripts/
  env_check.py         新機器第一個跑的：CUDA、sm_120、核心啟動
  model_report.py      參數量與 FLOPs；DiT 的參數配平
  reference.py         judge、真實天花板、metric sanity、損失地板、二值化與模糊的參考、GAN 探針的 null、穩健性空間的參考列
  train.py             訓練一個擴散網路（四個擴散設定、三個變因組合、預算探針與 patch 2 的變體）
  train_ae.py          訓練自編碼器、量 scale_factor、重建閘門
  train_vae.py         訓練設定 E 與它的變體、算似然、閘門 G-E(ii)
  train_gan.py         訓練設定 F、F0 與它們的變體、閘門 G-F(iii)
  sample.py            從 checkpoint 取樣成 10×8 網格（肉眼檢查）
  evaluate.py          一個 cell id → 生成（若缺）→ 評估 → cell JSON
  run_matrix.py        矩陣的執行器：--list / --dry-run / --run / --missing [--ablation]
  rescore.py           在穩健性的特徵空間裡重打分已存的生成集合
  train_cost.py        訓練 FLOPs 與受控短跑
  sampler_check.py     Phase 18 新取樣器開跑前的實作檢核（主資料集目錄）
  dit_guidance.py      引導分支與引導向量的診斷（主資料集目錄）
  figures.py           V 系列圖（讀 checkpoint 與生成集）
  aggregate.py         表格、F 系列圖、index.html（只讀 results/）
  reproduce.sh         固定順序的重現：MNIST 十一個階段，CIFAR-10 的先導與研究目錄七個，主資料集目錄八個
tests/                 61 個測試檔，CPU、合成資料
results/               cells/ train/ reference/ tables/ phase8/ robustness/ train_cost/ phase17/ phase18/（JSON 與表格入版控）
figures/               PNG、figures_log.json、index.html（入版控）
runs/                  CIFAR-10 的三個執行目錄 cifar10/（先導）、cifar10_b2/（三種子研究）、cifar10_primary/（主資料集），
                       各有自己的 dataset.json、results/、figures/ 與被忽略的 checkpoints/、data/、samples/、generated/
checkpoints/ data/ samples/ generated/   忽略
```

### 1.2 資料流

下圖以 MNIST 為例；路徑全部相對於工作目錄，在 CIFAR-10 的執行目錄裡執行時輸出就落在那個目錄底下（第 2.3 節）。

```
MNIST 或 CIFAR-10 (torchvision) --data.load_split--> Split[-1,1] float32 (N,C,H,W)
        |
        |  scripts/reference.py --judge                 -> checkpoints/judge.pt, results/reference/judge.json
        |  scripts/train_ae.py                          -> checkpoints/ae_s0.pt (含 scale_factor), results/train/ae_s0.json
        |  scripts/train.py --model M --train-seed s    -> checkpoints/M_s{s}.pt (含 ema), results/train/M_s{s}.json, samples/M_s{s}/epoch_e.png
        |  scripts/train_vae.py / train_gan.py          -> 同樣的命名；變體的摘要在 results/phase8/ablation/train/
        v
scripts/evaluate.py --cell {cell_id}
   parse_cell_id -> Cell(model, sampler, steps, knob, value, train_seed)
   registry.load_trained(...)      EMA 權重；潛空間模型與 C-link 另載入 ae_s0 成 LatentWrapper
   registry.build_sampler(...)     取樣器；gauss/gmm 在這裡就地擬合事後密度
   generate.generate_set(sampler)  -> generated/{cell_id}.pt (uint8) + .json (sidecar, git_commit)
   eval.report.evaluate_generated_set -> results/cells/{cell_id}.json   [永不覆寫]
        |
        |  scripts/run_matrix.py --run   對矩陣的每一格以子行程呼叫 evaluate.py，已有 JSON 者跳過
        v
scripts/aggregate.py   只讀 results/  -> results/tables/*, figures/F*.png, figures/index.html, README 標記區塊（只在 MNIST）
scripts/figures.py     讀 checkpoint 與 generated/ -> figures/V*.png, figures/figures_log.json
```

矩陣之外還有四條旁支，都只讀既有的權重或生成集合、各寫自己的目錄：`rescore.py`（穩健性重打分，
`results/robustness/`）、`train_cost.py`（訓練成本，`results/train_cost/`）、`sampler_check.py` 與 `dit_guidance.py`
（主資料集目錄的檢核與診斷，`results/phase18/` 與 `results/phase17/`）。

兩條不變量貫穿全部程式（§4.10 規則 1）：表格與 F 圖裡的每個數字只來自 `results/`；
V 圖裡的每張影像只來自儲存的生成集合，或 checkpoint 加上記錄在 `figures_log.json` 的種子。

### 1.3 相依與「從零寫」的邊界

`pyproject.toml` 只允許 `torch`、`torchvision`、`numpy`、`tqdm`、`matplotlib` 與開發用的
`pytest`（§2.1）。程式碼實際用到 torchvision 的只有三處：`data.load_split` 的
`torchvision.datasets.MNIST` 與 `torchvision.datasets.CIFAR10`（只用來下載並驗 md5、取出 uint8 陣列），
以及 `utils.save_image_grid` 的 `make_grid` / `save_image`。

以下全部在本倉庫內實作，不從函式庫匯入：正弦時間步嵌入、殘差區塊、注意力（顯式 q/k/v
矩陣乘法與 softmax，不用 `nn.MultiheadAttention`、`nn.TransformerEncoderLayer` 或
`F.scaled_dot_product_attention`）、U-Net、DiT、自編碼器、分類器、VAE、兩代 GAN、spectral normalization
（冪迭代）、雜訊排程、全部八個擴散取樣器、guidance、Flow Matching 損失、EMA、ELBO 與 IWAE、GMM 的 EM、
Fréchet 距離（`torch.linalg.eigh`，不用 scipy）、PRDC、TSTR/TRTS、記憶化檢查，以及表格用的 χ² 分位數（t 分位數是 `utils.T_975` 一張手寫的表）。
允許直接用的基本層：`nn.Conv2d`、`nn.ConvTranspose2d`（GAN 生成器）、`nn.Linear`、`nn.GroupNorm`、
`nn.LayerNorm`、`nn.Embedding`、`nn.Dropout`、`nn.MaxPool2d`、`nn.AdaptiveAvgPool2d`、激活函數、
分類器與 GAN 生成器內的 `nn.BatchNorm2d`（後者是 §2.1 為 Phase 8 放行的例外），以及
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

### 1.5 模型登錄表（`src/genlab/registry.py`）

腳本問「這個模型是什麼」的唯一地方。每個模型名對應一個 frozen 的 `ModelSpec`，欄位是：`family`（`diffusion`、`vae`、
`gan`、`ae_prior`）、`objective`（擴散的 `eps` 或 `velocity`，其他家族為 None）、`space`（`pixel` 或 `latent`）、
`samplers`（允許的取樣器）、`protocol`（主表用的取樣器與步數）、`vis_sampler`（視覺化取樣器）、`checkpoint_stem` 與
`checkpoint_seed`（checkpoint 是 `{prefix}{stem}_s{seed}.pt`，seed 預設跟著訓練種子）、`pixel_transform`（取樣器輸出到
像素的那一步）、`knob`（旋鈕：w、tau、psi）、`display`，以及有預設值的 `backbone`（擴散網路是 `unet` 還是 `dit`）。
`is_conditional(sampler)` 只對 C-link 的 `prior` 回 False。

下表是基本的十一個模型（`_BASE_SPECS` 八個、`_COMBINATION_SPECS` 三個）：

| 模型名 | 家族 | 目標 | 空間 | 骨幹 | 允許的取樣器 | 協定 (取樣器, 步數) | 像素轉換 | 旋鈕 |
|---|---|---|---|---|---|---|---|---|
| `ddpm_unet_pixel` | diffusion | eps | pixel | unet | ancestral, ddim, ddimmid, ddimflow, midflow | (ancestral, 1000) | identity | w |
| `fm_unet_pixel` | diffusion | velocity | pixel | unet | euler, heun, midpoint | (euler, 50) | identity | w |
| `ddpm_unet_latent` | diffusion | eps | latent | unet | ancestral, ddim | (ancestral, 1000) | decode_latent | w |
| `ddpm_dit_pixel` | diffusion | eps | pixel | dit | ancestral, ddim | (ancestral, 1000) | identity | w |
| `cvae_bern_pixel` | vae | — | pixel | — | prior, gmm, gauss | (prior, 1) | unit_to_signed | tau |
| `cgan_sn_pixel` | gan | — | pixel | — | direct | (direct, 1) | identity | psi |
| `cgan_mlp2014_pixel` | gan | — | pixel | — | direct | (direct, 1) | unit_to_signed | psi |
| `ae_prior_latent` | ae_prior | — | latent | — | prior, gauss, gmm | (gmm, 1) | identity | tau |
| `fm_unet_latent` | diffusion | velocity | latent | unet | euler | (euler, 50) | decode_latent | w |
| `ddpm_dit_latent` | diffusion | eps | latent | dit | ancestral, ddim | (ddim, 50) | decode_latent | w |
| `fm_dit_latent` | diffusion | velocity | latent | dit | euler | (euler, 50) | decode_latent | w |

前四個是單一變因的四個擴散設定（基準與軸向 B、C、D；軸向 A 是基準權重換取樣器）；E（VAE）、F（GAN）、F0（2014 年的
MLP GAN）與 C-link（`ae_s0` 的解碼器配三種先驗，`checkpoint_stem = "ae"`、`checkpoint_seed = 0`，沒有自己的網路）是 Phase 8
的家族；最後三個是 Phase 17 同時換兩個或三個變因的組合配方，名字照 `{目標}_{骨幹}_{空間}`。像素轉換的三種：`identity`
（不轉換）、`decode_latent`（除以 scale_factor 再解碼）、`unit_to_signed`（輸出在 [0, 1] 的模型映到 [-1, 1]）。

變體（§6 的消融、先導的預算探針、主資料集目錄的三個變體，第 11.1 節）也是模型名：`spec(name)` 對變體回傳基底的 spec，
只換名字，有自己訓練的變體再把 `checkpoint_stem` 換成自己的名字。基底可以在任一張表裡（Phase 18 的兩個變體的基底是組合配方）。

登錄表其餘的函式在用到它的章節說明：`config_for`、`dit_config_for`、`build_network`、`training_loss_fn`（第 7.3 節）；
`load_trained`、`load_autoencoder`、`sample_shape`、`pixel_transform`、`diffusion_sampler`、`build_sampler`（第 8.4 節）；
`sampling_network`、`probe_gflops`、`train_summary_path`（第 9.6 節）；`protocol_cells`、`flow_models`、`trained_recipes`
（第 12 節與第 9.8 節）。`matrix.py` 不匯入登錄表（`eval/report.py` 匯入 `matrix`，反向匯入會成環），所以模型名與取樣器名的
清單住在 `matrix.py`，登錄表讀它們。

為什麼要有這張表：Phase 7 之前每支腳本各自用 `if model == "ddpm_dit_pixel"` 之類的分支決定建哪個網路、要不要自編碼器、
走哪個取樣器。加一個模型要改六個地方，漏一個就是一支腳本安靜地把 VAE 當成 U-Net 建起來。名字比對在新名字上也會安靜地出錯：
以 `base_model(name) == "ddpm_dit_pixel"` 判斷骨幹時，`ddpm_dit_latent` 會被建成潛空間 U-Net，所以骨幹一律問 `spec.backbone`。
目前仍直接看名字的地方只有 `reproduce.sh` 的 `train_script_for`（以名字前綴挑訓練腳本）。

---

## 2. 設定與常數（`src/genlab/config.py`）

plan.md §4 的數字原則上只在這個檔案出現一次，其他模組讀它（少數常數住在用到它的模組：穩健性空間的定義與容差在
`eval/feature_spaces.py`、訓練成本量測的常數在 `scripts/train_cost.py`、閘門 G-E(ii) 的門檻在 `scripts/train_vae.py`、
Phase 17、18 診斷與取樣器檢核的常數在 `eval/guidance_branches.py`、`eval/guidance_vector.py`、`eval/sampler_check.py`）；`utils.metadata_block()`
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
| `image_size` | 28 |
| `channels` | (32, 64, 128) |
| `z_channels` | 4（主資料集目錄由標記檔改成 12） |
| `beta_kl` | 1e-4 |
| `num_groups` | 8 |

`ClassifierConfig`（§4.4）

| 欄位 | 預設 |
|---|---|
| `in_channels` | 1 |
| `channels` | (32, 64, 128) |
| `pool_after` | (True, True, False) |
| `adaptive_size` | 4 |
| `feature_dim` | 256 |
| `dropout` | 0.5 |
| `num_classes` | 10 |

`TrainConfig`（§4.5，protocol constant，所有擴散網路完全相同）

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
| `train_images` | None（用完整訓練集） |

`grad_clip` 可以是 None（不裁剪）；VAE 用的 `vae_train_config()` 是同一個 dataclass，只換 `lr = 1e-3`、`grad_clip = None`、
`ema_decay = 0`（EMA 的 shadow 每步都等於當下的權重）與 `p_uncond = 0`（VAE 沒有 null token）。

`AETrainConfig`：`batch_size = 128`、`epochs = 30`、`lr = 1e-3`，無 EMA；重建閘門的設定 `enforce_gate = True`（沒過時
`train_ae.py` 以非零結束）、`gate_tstr_pp = 1.0`、`gate_judge_pp = 0.5`、`gate_judge_enforced = True`（judge 那一項也算進
`passed`），以及 `grad_clip = None`。門檻放在設定裡，是因為主資料集目錄要換掉它們（第 2.3 節）。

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
| `tau_grid` / `tau_main` | (0.5, 0.7, 0.85, 1.0, 1.2) / 1.0（E 與 C-link 的先驗溫度） |
| `psi_grid` / `psi_main` | (0.5, 1.0, 1.5, 2.0, ∞) / ∞（F 與 F0 的截斷閾值） |
| `ablation_tau` / `ablation_psi` | 0.7 / 1.0（消融矩陣用的第二個旋鈕值） |

`generation_batch` 是 250。plan.md 的第一版寫 1000，Phase 9 把 §3.1 與 §4.6 改成 250；docstring 記的理由：注意力分數矩陣是顯式張量
（(B·heads, 196, 196)，有 guidance 時等效批次翻倍），而且在這台 GPU 上實測 batch 250
每張影像反而比 1000 快。實際批次記在每格的 `generation.generation_batch`。

`FigureConfig`：`vis_steps = 50`、`vis_w = 2.0`、`snapshot_epochs = (1, 2, 5, 10, 20, 40)`。
這些不是評估協定的一部分，改了不會動任何指標。

Phase 8 的家族各有自己的區塊：

- `VAEConfig`：`in_channels`、`image_size`、`d_z = 20`、`encoder_channels = (32, 64, 128)`、`fc_dim = 256`、
  `decoder_channels = (64, 32)`、`beta = 1.0`、`likelihood = "bernoulli"`（另有 `cb`、`gaussian`）、`data = "binarise"`
  （另有 `grey`、`dequantise`、`warp`）、`warp_gamma = 0.1`、`num_groups = 8`。
- `GANConfig`：預設是設定 F（`architecture = "dcgan"`、z 128 維常態、生成器通道 (256, 128, 64)、判別器 (64, 128, 256)、
  投影式條件、spectral norm、hinge 損失、Adam lr 2e-4 與 β (0, 0.9)、`n_dis = 2`、batch 128、`budget_updates = 18720`、
  `epochs = 40`、EMA 0.999、`standing_stats_batches = 100`、`fd_probe_samples = 2000`）。`gan2014_config()` 由它換出 F0：
  MLP 與 maxout、z 100 維均勻、串接式條件、沒有 SN、PyTorch 預設初始化、dropout 0.5、非飽和損失、SGD（lr 0.1、每步除以
  1.00004、下限 1e-6、動量 0.5 到 0.7）、`n_dis = 1`、batch 100、沒有 EMA 與 standing statistics。`r1_gamma` 與
  `orthogonal_beta` 預設 0，只有消融變體打開。
- `LikelihoodConfig`：IWAE 的 `iwae_k = 1000`，分塊 `chunk_images = 50`、`chunk_samples = 100`。
- `GMMConfig`：`gmm` 取樣器每類 10 個分量、EM 100 步、`variance_floor = 1e-4`；`ridge = 1e-6` 給 `gauss` 的全共變異高斯。

`DataConfig`（`name`、`channels`、`image_size`、`train_size`、`test_size`、`num_classes`，屬性 `image_shape`）預設是 MNIST
（1、28、60,000、10,000）；`CIFAR10_DATA` 是 3、32、50,000、10,000。它寫進每份紀錄的 `metadata.config`，一個數字屬於哪個
資料集可以從它自己的 JSON 讀出來。`PilotConfig` 是先導的常數：繼續條件的 `tstr_range_pp = 2.0` 與
`tstr_range_ceiling_std_multiple = 5.0`、訂 `mem_hist_max` 的分位數 `mem_hist_quantile = 0.999`、預算探針的倍數
`budget_multipliers = (1, 2, 4)`；MNIST 的 profile 也帶著它，只是沒有東西讀。

`Profile` 把上面全部綁在一起，共 20 個欄位：`name`、`smoke`、`data`、`pilot`、`schedule`、`unet`、`dit`、`ae`、
`classifier`、`train`、`ae_train`、`judge`、`evaluation`、`figures`、`vae`、`vae_train`、`gan`、`gan2014`、`likelihood`、`gmm`。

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
| 評估 | 1000/類, batch 250, TSTR 20 epoch, step_grid 4 點, ancestral 1000 | 10/類, batch 50, TSTR 2 epoch, `step_grid = (10,)`, `ancestral_steps = 50` | `ancestral_steps` 必須等於 T，否則 `registry.diffusion_sampler` 會擋下祖先取樣的格位 |
| 圖 | vis 50 步, 六個快照 epoch | vis 5 步, `snapshot_epochs = (1,)` | 只跑一個 epoch |
| VAE | d_z 20, 通道 (32, 64, 128) | d_z 4, 通道 (8, 16, 32), fc 32, 解碼器 (16, 8); 1 epoch, 512 張 | 縮小 |
| GAN（F 與 F0） | 18,720 次 G 更新 | 4 次 G 更新、1 epoch、窄通道或窄 MLP, standing 2 批, FD 探針 100 張 | 縮小 |
| 似然、GMM | IWAE k 1000; 10 個分量、EM 100 步 | k 10、分塊 10; 2 個分量、EM 10 步 | 縮小 |

沒改的：batch 128、lr 2e-4、p_uncond 0.1、grad_clip 1.0、w_grid、AE 的 lr 與 batch、分類器設定。
全部跑在測試的合成 fixture 上（第 13 節），不下載資料。CIFAR-10 形狀的冒煙是 `cifar10_smoke_profile()`：同一套縮小，
只換形狀（`with_dataset_shapes`），再關掉自編碼器的閘門（冒煙訓練打不到門檻）。

### 2.3 執行目錄、標記檔與 CIFAR-10 的 profile

程式的輸出路徑全部相對於工作目錄，所以資料集由工作目錄決定。倉庫根目錄沒有標記檔，是 MNIST；一個目錄有
`dataset.json`（`config.DATASET_MARKER`）且寫著 `{"dataset": "cifar10"}` 就是 CIFAR-10，在那裡執行的每支腳本只讀寫那個目錄底下。
標記檔另外可以帶三個欄位：`study`（`pilot`、`main`、`primary`，`config.STUDIES`；沒寫是 `pilot`）、`budget_multiplier`（沒寫是 1）
與 `ae_z_channels`（沒寫是 `AEConfig` 的值）。`run_marker()` 是唯一的讀取點，回傳 `RunMarker`，值不合文法就報錯；
環境變數 `GENLAB_DATASET`（`config.DATASET_ENV`）有設時必須與標記相符，否則丟 `RuntimeError`。`dataset_name()` 與
`data_config()` 都經由它。

為什麼要分目錄，而不是開分支或在檔名加後綴：cell id 的文法（第 11.1 節）不帶預算、也不帶 judge，而矩陣的執行規則是
「已有 JSON 就跳過、永不覆寫」（§2.4 第 3 條）。不同預算或不同 judge 的執行若共用一個目錄，後一次會安靜地沿用前一次的
格位，主表就混了兩種預算而沒有任何錯誤訊息。分支也隔不開：它帶著版控的 MNIST 格位與參考值。`tests/test_phase12_study.py`
與 `tests/test_phase13_primary.py` 把各目錄之間會相撞的 id 釘成測試。

`get_profile(smoke)` 依標記分派：

| 目錄 | 標記 | profile | 名字 |
|---|---|---|---|
| 倉庫根目錄 | 無 | `default_profile()` | `default` |
| `runs/cifar10/` | `dataset = cifar10`（`study` 預設 `pilot`） | `cifar10_profile(1)` | `cifar10` |
| `runs/cifar10_b2/` | `study = main`、`budget_multiplier = 2`、`ae_z_channels = 12` | `cifar10_profile(2, 12)` | `cifar10_b2` |
| `runs/cifar10_primary/` | `study = primary`、`budget_multiplier = 4`、`ae_z_channels = 12` | `cifar10_primary_profile(4, 12)` | `cifar10_primary_b4` |

CIFAR-10 的目錄加 `--smoke` 一律走 `cifar10_smoke_profile()`。

`with_dataset_shapes(profile, data)` 只把通道數與邊長寫進每個網路的設定（U-Net 的進出通道、DiT、自編碼器、分類器、VAE、
兩代 GAN），寬度、深度與配方一個都不動：問題是「換資料集之後」，不是「換一組調過的網路之後」。

`cifar10_profile(budget_multiplier, ae_z_channels)` 由它出發，與 MNIST 的協定只差下列幾件事：

- 預算以步數計：50,000 張、batch 128、`drop_last` 時一個 epoch 是 390 步，`CIFAR10_EPOCHS = 48` 個 epoch 就是 MNIST 的
  18,720 步。倍數只放大 epoch 數（`train`、`vae_train`、兩代 GAN）與 GAN 的 `budget_updates`；學習率、EMA 與評估常數不動。
  自編碼器的 epoch 數不隨倍數放大：它是第一階段的參考物，不是被比較的配方。
- 閘門只記錄不擋：`judge.enforce_min_accuracy = False`、`ae_train.enforce_gate = False`（99 % 與重建門檻是 MNIST 的值）。
- `mem_hist_max = CIFAR10_MEM_HIST_MAX`（16.0）。這個值依 `PilotConfig.mem_hist_quantile` 的規則在第一格評估之前訂下
  （`reference.py --sanity` 記下真實測試集到訓練集最近鄰距離的分位數，第 99.9 百分位無條件進位）；它是 None 時
  `evaluate.py` 拒絕評估，因為分箱一旦用過就不能再換。
- `ae_z_channels` 不是 None 時換掉潛碼通道數。

`cifar10_primary_profile(budget_multiplier=4, ae_z_channels=12)` 再改三件事，都是「不再沿用 MNIST 的值」：judge 的
`min_test_accuracy = 0.80` 並且會擋；自編碼器的重建閘門會擋，TSTR 差的門檻 1.5 pp，judge 差那一項只記錄
（`gate_judge_enforced = False`）；自編碼器訓練加上 `grad_clip = 1.0`，與擴散網路相同。judge 差可以單獨不擋，是因為 CIFAR-10
的 judge 讀真實影像本身就遠低於 MNIST 的準確率，擋那一項說的是 judge 而不是自編碼器。

另一個模組常數是 `LATENT_DIT_PATCH_SIZE = 1`（潛空間 DiT 的 patch，第 5.4 節）。它是模組常數而不是 `DiTConfig` 的欄位，
所以像素 DiT 的設定與每個目錄序列化的 metadata 都不多出一個鍵。

---

## 3. 資料（`src/genlab/data.py`）

三件事在這裡定案：

1. **數值範圍**：影像一律是 float32 的 (N, C, H, W)，落在 [-1, 1]；MNIST 是 (N, 1, 28, 28)，CIFAR-10 是 (N, 3, 32, 32)。前向過程
   `x_t = √ᾱ_t·x_0 + √(1−ᾱ_t)·ε` 假設 x_0 的尺度與標準常態相當；[0, 1] 會讓訊號有非零均值。
2. **uint8 是唯一的儲存格式**，真實資料與生成資料走同一條轉換路徑，量化差異才不會混進指標。
3. **不用 `DataLoader`**：整個 split 常駐裝置記憶體，批次由一個 `torch.Generator` 的
   permutation 切出。Windows 上 worker 是 spawn，`num_workers > 0` 每個 epoch 都要重啟行程。

### 3.1 `Split`

frozen dataclass，欄位 `images`、`labels`。`__post_init__` 檢查形狀是 (N,) 加上
`data_config().image_shape`（所以由工作目錄的標記決定，第 2.3 節）、標籤數相符、標籤 dtype 為 int64。方法 `__len__`、`to(device)`、`class_counts()`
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

先看 `data_config()`：CIFAR-10 的目錄交給 `_load_cifar10`，其餘走 MNIST。

MNIST 直接建 `torchvision.datasets.MNIST`；不自己實作鏡像回退，因為現行 torchvision 的
`MNIST.mirrors` 已把 ossci 鏡像排第一並用內建 md5 驗證。下載失敗時包成 `RuntimeError`，
訊息列出鏡像清單並說明手動放檔到 `data/MNIST/raw/` 後以 `download=False` 重跑。取
`dataset.data`（(N, 28, 28) uint8）與 `dataset.targets`，不逐項走 PIL；斷言筆數等於
`EXPECTED_SIZES`（train 60,000、test 10,000）；`from_uint8(raw.unsqueeze(1))` 後包成 `Split`。

CIFAR-10 走 `torchvision.datasets.CIFAR10`（下載時驗 md5）。`.data` 是通道在最後的 (N, 32, 32, 3) uint8 陣列，
`permute(0, 3, 1, 2)` 成 (N, 3, 32, 32) 後走同一個 `from_uint8`；筆數對 `DataConfig` 的 50,000／10,000 斷言。
不做任何資料增強：翻轉與裁切會同時改變真實天花板與每一格，比較的基準就跟著動了。下載失敗時的訊息說明手動放檔的位置。
主資料集目錄的 `data/` 是指向先導目錄的 junction，同一份下載不重下。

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
| `gmm` 的 EM 初始化 / 擬合前編碼器輸入的資料表示法（如動態二值化） | `fit\|{model}\|s{train_seed}`、`fit\|data\|{model}\|s{train_seed}` | `matrix.fit_seed`、`registry.build_sampler` |
| GAN 的 FD 探針的固定 z / standing statistics 的 z | `fd_probe\|{model}\|s{seed}` / `standing\|{model}\|s{seed}` | `training_gan.py` |
| VAE 閘門的二值化 / IWAE 的重要性樣本與二值化 | `gate\|binarize` / `iwae\|{model}\|s{seed}`、`iwae\|binarize` | `scripts/train_vae.py` |
| 二值化與模糊的參考 | `reference\|binarize\|test`、`reference\|blur\|split` | `scripts/reference.py` |
| 穩健性 judge `judge_s1` | `robust\|judge_s1` | `eval/feature_spaces.py` |
| 取樣器檢核的初始雜訊 | `phase18\|sampler_check` | `eval/sampler_check.py` |
| 診斷的真實影像與掃描 | `phase17\|branches\|real`、`phase18\|sweep\|real` 等 | `scripts/dit_guidance.py` |

`run_name` 在正式訓練等於模型名，smoke 時是 `smoke_{model}`（第 7.3 節）。cell JSON 的 `seeds` 區塊記
`train`、`gen`、`tstr`，有事後密度擬合的格位另記 `fit`（`utils.SEED_KEYS`）。

四個設計要點：

- `gen_seed` 不依賴旋鈕值：同一個網路在不同 τ 或 ψ 下抽到同一批雜訊，旋鈕掃描的影像逐張配對。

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

同一個類別在像素與潛空間上都能跑：MNIST 是 28×28（`in/out = 1`）與 7×7（`in/out = 4`，解析度序列 7 → 4 → 2），
CIFAR-10 是 32×32（`in/out = 3`）與 8×8（`in/out` 等於標記檔的 `ae_z_channels`，序列 8 → 4 → 2）。進出通道由
`with_dataset_shapes` 與 `registry.build_network`（潛空間時換成 `profile.ae.z_channels`）決定，寬度與深度不變。
實測參數量見 `results/reference/unet_params.json`。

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

- `grid = image_size // patch_size`，`image_size` 不能被 patch 整除時報錯；MNIST 像素是 28 // 2 = 14、196 個 token，
  CIFAR-10 像素是 32 // 2 = 16、256 個 token。`null_label_index = config.num_classes`（普通屬性）。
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

潛空間的 DiT（Phase 17 的組合配方 `ddpm_dit_latent`、`fm_dit_latent` 與 Phase 18 的變體）是同一個類別，設定由
`registry.dit_config_for(name, profile)` 一處推導：先由 `latent_dit_config` 把 `image_size` 換成影像邊長的四分之一、
`in_channels` 換成 `z_channels`、`patch_size` 換成 `config.LATENT_DIT_PATCH_SIZE = 1`（每個潛碼位置自成一個 token，
主資料集是 8×8 = 64 個），再套變體對 `dit` 區塊的覆寫（`ddpm_dit_latent_p2` 的 patch 2，16 個 token）。寬度與深度沿用像素 DiT。
推導放在 `build_network` 裡面而不是交給呼叫端，是因為 patch 1、12 個潛碼通道的潛空間 DiT 與 patch 2、3 個通道的像素 DiT
每一個權重的形狀都相同（token 維度都是 12，位置嵌入不存檔）：建錯了網路再載入權重，`load_state_dict` 不會報錯。
測試因此檢查建出來的網路的 patch、token 數與參數量，而不只是權重形狀。

### 5.5 `autoencoder.py`

這裡的 `ResidualBlock(channels, num_groups)` 與 `blocks.ResidualBlock` 是不同的類別：無條件，
`h = conv1(silu(norm1(x))); h = conv2(silu(norm2(h))); return h + x`。

`Encoder`：三個階段，`stride = 1 if index == 0 else 2`，所以 28 → 28 → 14 → 7（CIFAR-10 是 32 → 32 → 16 → 8）；每階段
`Conv2d(in, out, 3, stride, 1) → GroupNorm → SiLU → ResidualBlock`；最後
`to_moments = Conv2d(128, 2·z_ch, 1)`，`moments.chunk(2, dim=1)` 得 `(mu, logvar)`，MNIST 各 (B, 4, 7, 7)，主資料集各 (B, 12, 8, 8)。

`Decoder`：`from_latent = Conv2d(z_ch, 128, 1)`；通道倒序 [128, 64, 32]，每級
`ResidualBlock → GroupNorm → SiLU`，非最後一級再接 `_UpsampleConv`（最近鄰放大 2 倍後
`Conv2d(in, out, 3, 1)`），7 → 14 → 28；`to_image = Conv2d(32, in_channels, 3, 1)`。**最後一層線性、沒有 tanh**。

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

`Classifier(config)`：第一層的輸入通道是 `in_channels`；對 `zip(channels, pool_after)` 的每一對建
`Conv2d(in, ch, 3, 1) → BatchNorm2d → ReLU(inplace)`，`pool` 為真時再接 `MaxPool2d(2)`，
所以 28 → 14 → 7（CIFAR-10 是 32 → 16 → 8），第三個 block 維持那個邊長；`AdaptiveAvgPool2d(4)` 讓兩個資料集的特徵層形狀相同；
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
所以 TRTS、FD、density、coverage 共用同一個失效模式，這是 caption 必須寫明的代價；第 9.7 節的穩健性空間就是為它加的對照。

### 5.7 `vae.py`：設定 E 的類別條件 VAE

Kingma & Welling 2014 的 VAE，標籤照 Kingma et al. 2014 的 M2 接進來：p(y) 均勻、p(z) = N(0, I)、編碼器 q(z | x, y)、
解碼器 p(x | y, z)。

- `CVAEEncoder`：影像串上十個 one-hot 常數通道（`one_hot_channels`）→ 兩層 4×4 stride-2 卷積把邊長壓到四分之一
  （28 → 7、32 → 8）→ 一層 3×3 卷積，每層後接 GroupNorm 與 SiLU → FC（`fc_dim`）→ 一個 Linear 同時吐出 (μ, log σ²)，各 d_z 維。
- `CVAEDecoder`：[z ⊕ Embedding(y)] → 兩層 FC 到「瓶頸通道 × (邊長/4)²」→ 兩層 4×4 stride-2 轉置卷積 → 3×3 卷積輸出
  **logits** ℓ。`spatial_size` 要求邊長是 4 的倍數，`decoder_channels` 必須恰好兩層，否則放大不回原尺寸。
- `CVAE`：`encode`、`decode_logits`（回 ℓ，似然在 logits 上算才不會在機率貼近 0 或 1 時失去精度）、`decode`（回解碼器均值：
  Bernoulli 與高斯是 σ(ℓ)，continuous Bernoulli 是 μ(λ) = 1/(1 − e^{−ℓ}) − 1/ℓ 而不是 λ 本身，扭曲變體再以 f_γ⁻¹ 映回原始的 [0, 1]）。
  `likelihood = "gaussian"` 時多一個全域可學的純量 `log_sigma`。

網路只負責形狀；似然與資料表示法成對地住在 `baselines/vae.py`（第 7.7 節）。`validate_vae_config` 拒絕不成對的組合
（Bernoulli 只配動態二值化，連續似然配灰階、去量化或扭曲），因為 Bernoulli 只對二值資料是密度。生成影像是解碼器的均值、不抽樣；
均值落在 [0, 1]，所以 spec 的像素轉換是 `unit_to_signed`。

### 5.8 `gan.py`：設定 F 與 F0

**設定 F**（DCGAN 的尺度，Miyato et al. 2018 的 spectral norm 與 Miyato & Koyama 2018 的投影式判別器）：

- `Generator`：z（128 維）→ FC 到 256 × (邊長/4)² → 條件 BatchNorm → ReLU → 兩層 4×4 stride-2 轉置卷積（128、64 通道，各接條件 BN
  與 ReLU）→ 3×3 卷積到影像通道數 → tanh。
- `ProjectionDiscriminator`：4×4 stride-2 卷積（64）→ LeakyReLU 0.1 → 4×4 stride-2（128）→ 3×3（256）→ 全域平均得 φ →
  ψ(φ) + e_yᵀ V φ。每一個權重（含投影表 V）都做 spectral norm；判別器沒有 BatchNorm。

**Spectral norm 自己寫**（`_SpectralNormMixin`，接在 `SNLinear`、`SNConv2d`、`SNEmbedding` 上）：W 攤成 (out, −1) 的矩陣，持久的
u、v 以一輪冪迭代逼近奇異向量，σ = uᵀ W̃ v，前向用 W / σ；訓練時每次前向更新 u、v，eval 不更新，梯度只穿過 W。
**條件 BatchNorm**（`ConditionalBatchNorm2d`）：`BatchNorm2d(affine=False)` 接每類的增益 1 + Embedding(y) 與偏置 Embedding(y)，
兩張表零初始化，所以初始時就是無仿射的 BN。BatchNorm 在擴散網路裡不用，在這裡是 §2.1 為 Phase 8 放行的例外；EMA 生成器的
running statistics 與平均後的權重不配，所以訓練迴圈在寫最終 checkpoint 前重算 standing statistics（第 7.7 節）。

**診斷 F0**（Goodfellow et al. 2014、Mirza & Osindero 2014 的條件 MLP GAN）：`MLPGenerator2014` 是 z ~ U[−1, 1]¹⁰⁰ → 200 ReLU、
y → 1000 ReLU、合併 → 1200 ReLU → 影像像素數的 sigmoid；`MaxoutDiscriminator2014` 是 x → maxout 240 × 5、y → maxout 50 × 5、
合併 → maxout 240 × 4 → 一個 logit，兩邊的隱藏層後都有 dropout 0.5，判別器看 [0, 1] 的影像。沒有 SN、沒有 BN、PyTorch 的預設
初始化。輸出在 [0, 1]，所以 spec 的像素轉換是 `unit_to_signed`。

`build_generator`、`build_discriminator` 依 `GANConfig.architecture` 挑類別；起始邊長是影像邊長的四分之一、輸出通道等於影像通道，
所以 CIFAR-10 的 F 是 FC 256·8·8 與 3 個輸出通道。F0 只在 MNIST 的矩陣裡。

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
`posterior_coef_x0`、`posterior_coef_xt`。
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

逐樣本獨立丟棄。即使 `p_uncond = 0` 也抽一次亂數，generator 的消耗才不隨 `p_uncond` 的值改變。

兩個診斷用的包裝也在這個檔案。它們都滿足 `ConditionalModel`（有 `null_label_index`、可以被呼叫），所以取樣器與
`guided_prediction` 一行都不用改；它們不是模型，不進登錄表與矩陣，只有 `scripts/dit_guidance.py` 用（第 9.10 節）。

- `BranchSwap(cond_model, uncond_model)`：標籤是 null token 的列交給無條件網路，其餘的列交給條件網路，每個網路只看到屬於它的
  那幾列。兩個引數是同一個網路時，結果就是那個網路。用來問「把 DiT 的無條件分支換成 U-Net 的，會怎樣」。
- `GuidanceTransplant(base, guide, w, active=None)`：回傳 `base(x, t, y) + (w − 1)·(guide(x, t, y) − guide(x, t, ∅))`，
  也就是條件預測來自一個網路、引導向量整個來自另一個網路。與 `BranchSwap` 的差別：引導向量是同一個網路的兩個分支之差，
  兩個網路之間共同的偏移在相減時消掉；在 `guide` 的兩個分支加上同一個張量，輸出不變（測試就是這樣寫的）。
  它回傳的**已經是引導後的預測**，所以取樣器要以 w = 1 呼叫它；收到 null 標籤的列就表示呼叫端又套了一次引導，直接報錯，
  否則錯的結果與對的結果長得一樣。`active(t)` 是引導的時間窗，只看時間步、不數呼叫次數；回傳 False 的時間步只給條件預測。
  `base` 與 `guide` 是同一個網路時共用條件預測，算式寫成與 `guided_prediction` 相同，結果逐位元相同。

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

DDIM 還接受一個選用的 `timesteps`：直接指定時間步子序列（經 `_checked_sequence` 檢查是整數、落在 0…T−1、嚴格遞減），
不給時與上面逐位元相同。取樣器 `ddimflow` 就是給它 `flow_grid_timesteps` 的結果。

**flow 格點與 ε 模型的中點法（取樣器 `ddimflow`、`ddimmid`、`midflow`）。** 出發點是一個恆等式：η = 0 的 DDIM 在變數
(u = x/√ᾱ, s = √(1−ᾱ)/√ᾱ) 裡就是 Euler 的一步；Flow Matching 的 Euler 在線性路徑上換成同一組變數，是同一個更新式。
所以「Flow Matching 的二階取樣器對 DDIM」同時差了三件事：網路、積分器的階數、取樣時走過的訊雜比。這三個取樣器全部跑在
ε 網路上，讓每一件事都有一對只差那一項的設定。

- `NoiseLevel(alpha, sigma)` 表示一個雜訊水準 x = α·x_0 + σ·ε，導出 `ratio`（s = σ/α）與 `flow_time`（訊雜比相同的 Flow Matching
  時間 α/(α + σ)）。`noise_levels(schedule)` 讀的就是 `ddim_sample` 讀的那個 `alphas_cumprod`；`CLEAN = NoiseLevel(1, 0)` 是完全去噪的那一端。
- `flow_grid_timesteps(schedule, steps)`：Flow Matching 均勻時間格點各自最近的時間步（`_nearest`，平手取較大的時間步）。
  最吵的時間步 T−1 的 flow 時間不是 0，所以格點從它開始均分到 1。兩個格點撞在同一個時間步上時報錯，而不是安靜地少走一步。
- `ddim_move(x, eps, start, end)`：η = 0 的 DDIM 由一個雜訊水準走到另一個。
- `second_order_weights(c) = (1 − 1/(2c), 1/(2c))`：節點落在這一步的 c 處時兩個斜率的權重。節點取整數時間步之後 c 不會恰好是 1/2，
  沿用中點法的 (0, 1) 方法就只剩一階。
- `midpoint_update`：二階兩階段公式的最後一行，積分變數是 `ratio`（s）或 `flow`（Flow Matching 時間，速度由 ε 換算）。
- `midpoint_integrate(predict, x, plan, variable)`：核心迴圈，只收 (起點的鍵, 起點, 節點的鍵, 節點, 終點) 的清單與 `predict(x, 鍵)`，
  不知道排程也不知道時間步。測試因此可以餵它理想化的雜訊水準，直接驗「在均勻的 Flow Matching 時間上與 `flow.midpoint_sample` 相同」
  這類恆等式。
- `midpoint_plan(schedule, steps, grid)`：`grid = "ddim"` 的起點是 DDIM-2N 序列的偶數項（一步涵蓋兩個移動），`grid = "flow"` 的起點是
  flow 格點；節點是嚴格落在這一步裡、最接近中點的整數時間步；最後一步由最後一個起點直接走到 ᾱ = 1。2N ≥ T 時報錯
  （節點只剩 t = 0 可選）。
- `ddim_midpoint_sample(..., grid="ddim")`：介面與 `ddim_sample` 相同，沒有 η；N 步是 2N 次網路呼叫。`grid = "ddim"` 是 `ddimmid`、
  `grid = "flow"` 是 `midflow`。

三個實作上的選擇，都有理由：網路只在整數時間步上被呼叫，係數由那個時間步的雜訊水準精確算（把 ε 網路包成連續時間的速度場會讓
狀態實際的訊雜比與告訴網路的時間步差到半格）；節點不在正中間時權重跟著改（上面的 `second_order_weights`）；節點不放在低雜訊端
（網路在那裡認不出剩下的雜訊，下一節 Heun 的問題就出在那裡），所以最後一步的節點帶著起點一半左右的雜訊。
`tests/test_phase18_samplers.py` 把「低雜訊端只認得出一部分雜訊」的模型寫成已知答案：節點放在 t = 0 的寫法留下雜訊，`ddimmid` 不留。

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

兩個二階取樣器 `heun_sample` 與 `midpoint_sample` 的介面與 `euler_sample` 完全相同（`x_init`、`on_step(k, x)`，generator 只用來抽 x_0，
所以同一個種子下三者從同一批雜訊出發）。每一步呼叫網路兩次，N 步是 2N 次，與 Euler 的 2N 步等量。

```python
# Heun：v0 = v(x, t_k); v1 = v(x + h·v0, t_k + h); x += (h/2)(v0 + v1)    最後一步的右端寫成 1.0
# 中點：v0 = v(x, t_k); x += h · v(x + (h/2)·v0, t_k + h/2)
```

兩者的差別只有第二次取速度的位置：Heun 在每一步的末端，所以最後一次取值在 t = 1；中點法在中間，最大的 t 是 1 − h/2。
這個差別在路徑的終點決定一切。沿著路徑，速度場是 `(D(x, t) − x)/(1 − t)`（D 是去噪後的影像），對 x 的依賴隨 1/(1 − t) 變硬。
Heun 最後一步的預測點已經是去噪後的影像，網路在那裡回傳的接近 x 本身而不是軌跡的斜率；兩者取平均，最後的影像裡就留下一部分初始雜訊，
大小與步長成正比。中點法不碰 t = 1，對「殘留雜訊隨 1 − t 線性衰減」這個模型與 Euler 一樣恰好落在 D 上。
`tests/test_flow.py::test_the_end_of_the_path_is_stiff_and_only_heun_evaluates_there` 把它寫成已知答案：理想速度場下 Euler 與中點法
得到 D，Heun 得到 D + (h/2)·x_0。兩者都保留在矩陣裡（第 11.1 節）。

### 6.6 `latent.py`

`LatentWrapper(autoencoder, scale_factor)` **刻意不是 `nn.Module`**：它不含可訓練參數；做成
Module 會讓自編碼器出現在 `model.parameters()`，擴散的參數量與 optimizer 的參數群組都會把
第一階段算進去，而 §4.7 要求主表的參數欄只算擴散網路。建構時把自編碼器 `eval()` 並對每個
參數 `requires_grad_(False)`。

- `latent_shape` 屬性：`(z_channels, image_size // 4, image_size // 4)`，由自編碼器的設定算出（編碼器固定降採樣兩次）：
  MNIST 是 (4, 7, 7)，CIFAR-10 主資料集是 (12, 8, 8)。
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

亂數消耗順序固定：編碼（重參數化雜訊）→ 標籤丟棄 → 內層損失（時間步、ε）。`schedule` 可以是 None：潛空間的速度模型
（`fm_unet_latent`、`fm_dit_latent`）由 `registry.training_loss_fn` 包一個丟掉 schedule 位置的轉接函式，把 `flow_loss` 交進來，
編碼、丟標籤、抽樣的順序與潛空間的 ε 模型相同。每步重新編碼而不是
預先編碼整個資料集，否則每張影像只有一個固定的後驗樣本，目標分布比真正的後驗窄。

不 clamp 的理由：縮放後的潛碼大致單位變異，P(|Z| > 1) = 31.7% 的座標會被 clamp 到 [-1, 1] 截斷。

---

## 7. 訓練：共用迴圈、各家族的訓練腳本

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
3. `optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, betas=config.betas, weight_decay=config.weight_decay)`
   （擴散網路是 2e-4、(0.9, 0.999)、0；VAE 是 1e-3）。沒有學習率排程、沒有 warm-up。
4. `ema = EMA(model, config.ema_decay)`：shadow 是初始化模型的 deepcopy，從第一步就開始平均，
   沒有起始延遲、沒有偏差修正。
5. 兩個 generator：`data_gen`（CPU，種子 `data|{name}|s{seed}`）、`noise_gen`（訓練裝置，種子 `noise|{name}|s{seed}`）。
6. `curve = LossCurve(100)`；CUDA 時 `reset_peak_memory_stats`。
7. **續跑**（`resume and last_path.exists()`）：以 `torch.load(last_path, map_location="cpu")` 讀入，載回 `model`、`ema`、
   `optimizer`、`step`、`epoch`、`total_seconds`、`peak_vram_bytes`、`loss_curve_state`，兩個 generator 直接 `set_state`。
   讀到 CPU 是必要的：以 `map_location=device` 在 CUDA 上讀，CPU generator 的 ByteTensor 狀態會被搬到 GPU，`Generator.set_state`
   拒收；模型、EMA 與 optimizer 的狀態由各自的 `load_state_dict` 搬到參數所在的裝置。續跑與一路跑完是同一條軌跡。
8. `per_epoch = steps_per_epoch(len(split), config.batch_size, config.drop_last)`（MNIST 468、CIFAR-10 390）；
   `total_steps = per_epoch × config.epochs`。
9. `model.train()`；`for epoch in range(state.epoch, config.epochs)`。
10. 每個 epoch：`epoch_start = perf_counter()`；對 `iter_batches(split, config.batch_size, generator=data_gen, drop_last=config.drop_last)` 的每批：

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

decay 0.999 對應約 1000 步的有效視窗，涵蓋 MNIST 18,720 步的最後約 5%。

```python
class LossCurve:
    def add(self, step, loss):
        bucket = (step - 1) // self.stride     # step 從 1 起算
        ...累加 sums[bucket]、counts[bucket]
    def values(self): return [total / count for ...]   # MNIST 的預算是 188 個點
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

`scripts/train.py --resume` 傳 `resume=True`（`train_vae.py`、`train_gan.py` 同）；`reproduce.sh` 的 train 階段自動判斷：最終
checkpoint 與訓練摘要都在就跳過，只有 `_last.pt` 就加 `--resume`，否則從頭訓練。
訓練摘要 JSON 以 `overwrite=True` 寫，CSV 是 append，所以重訓同一個網路前要先刪 CSV，
否則會留下兩次執行的混合。

**接續訓練（預算探針）。** 有 `resume_from` 的變體（先導的 `ddpm_unet_pixel_b2` 等、主資料集目錄的 `*_b8`，第 11.1 節）是
「同一個網路訓練得更久」，不是另一次從頭訓練。`training.prepare_continuation(run_name, origin_run, train_seed)` 在探針自己還沒有
`_last.pt` 時確認 origin 已跑完（沒跑完丟 `FileNotFoundError`），把 origin 的 `_last.pt` 複製成探針的續跑點，回傳出處
（`model`、`checkpoint`、`epoch`、`step`、`total_seconds`）；`continuation_provenance` 單獨從 origin 跑完之後不再改變的 `_last.pt`
重建出處，給第一次接續就被中斷、之後以 `--resume` 續跑的那一次用。訓練迴圈沒有依總步數而定的排程，`_last.pt` 帶著模型、EMA、
optimizer 與兩個 generator 的狀態，所以接續與一路跑到較大的預算是同一條軌跡（CPU 上的測試逐位元比對）。

### 7.3 `scripts/train.py` 的分派

旗標：`--model`（必填）、`--train-seed {0, 1, 2}`（必填）、`--resume`、`--smoke`。`--model` 的選項直接由 `matrix` 的四張表組成：
`DIFFUSION_MODELS`（四個擴散設定）、`PILOT_VARIANTS`（先導的預算探針）、`COMBINATION_MODELS`（三個組合配方）、`PRIMARY_VARIANTS`
（主資料集目錄的三個變體）；矩陣多了一個擴散配方，這支腳本自動就能訓練它。組合配方與 `PRIMARY_VARIANTS` 在主資料集目錄以外以
`SystemExit` 拒絕（`--smoke` 除外），免得別的目錄多出一份追蹤中的訓練摘要而矩陣裡沒有它的格位。

`run_name = f"smoke_{model}" if smoke else model`，它同時決定 checkpoint 檔名與兩個 generator
的種子鍵；smoke 的 checkpoint 必須與正式分開，否則隨手一次 `--smoke` 會覆寫正式權重。

執行順序：

1. `profile = registry.config_for(model, get_profile(smoke))`：變體的覆寫（探針的 epoch 數、patch 大小）與潛空間 DiT 的 `dit` 區塊
   在這裡套上，所以訓練摘要的 `metadata.config` 自己寫明這個網路實際的設定。
2. `plan_continuation(model, run_name, train_seed, resume, smoke)`：在載入任何資料之前決定怎麼開始。有 `resume_from` 的變體沒有
   「從頭訓練」這條路：自己還沒有續跑點時呼叫 `prepare_continuation` 接續；自己已有續跑點卻沒加 `--resume` 時拒絕，因為
   `train()` 在沒有 `resume` 時會無視續跑點、用變體的種子從頭開始，摘要看起來完全正常。它讀合併的 `ALL_VARIANTS`。
3. 目標與骨幹問 spec（`spec.objective == "velocity"`、`spec.backbone == "dit"`），只用來決定設定要印哪幾行。
4. 資料：`load_split("train", device)`；smoke 時 `per_class_subset(split, 512 // 10 = 51, seed=train_seed)`（實得 510 張）。
   `schedule = NoiseSchedule(profile.schedule, device)` 無條件建構，對速度模型是死的。
5. 潛空間模型以 `registry.load_autoencoder(profile, smoke, device)` 載入 `checkpoints/ae_s0.pt`（smoke 為 `smoke_ae_s0.pt`），
   **不跟 `--train-seed` 走**：三個種子共用同一個 `ae_s0`（§4.8），潛空間各列的 ± 因此只量擴散階段的變異。
6. `model_factory` 是 `registry.build_network(model, profile)`；`loss_fn = registry.training_loss_fn(model, profile, schedule=..., wrapper=...)`。
7. 呼叫 `training.train()`，CSV 日誌寫到 `results/train/`（smoke 時 `results/train/smoke/`）。
8. 寫摘要（smoke 不寫）：`model`、`train_seed`、`train()` 的摘要與 `metadata`，路徑由 `registry.train_summary_path` 決定（第 7.6 節）；
   接續訓練的變體另記 `resumed_from`（中斷後續跑的那一次沿用上一次摘要的出處，沒有摘要時由 `continuation_provenance` 重建）。

網路與損失由登錄表依 spec 組出：

| spec 的（目標, 空間, 骨幹） | 網路（`build_network`） | 損失（`training_loss_fn`） | 例子 |
|---|---|---|---|
| (eps, pixel, unet) | `UNet(profile.unet)` | 丟標籤後 `ddpm_loss` | `ddpm_unet_pixel` |
| (velocity, pixel, unet) | `UNet(profile.unet)`（完全相同） | 丟標籤後 `flow_loss` | `fm_unet_pixel` |
| (eps, pixel, dit) | `DiT(dit_config_for(...))` | 丟標籤後 `ddpm_loss` | `ddpm_dit_pixel` |
| (eps, latent, unet) | `UNet`，進出通道換成 `z_channels` | `latent_loss_fn(wrapper, schedule, ddpm_loss, ...)` | `ddpm_unet_latent` |
| (velocity, latent, unet) | 同上 | `latent_loss_fn(wrapper, None, 轉接後的 flow_loss, ...)` | `fm_unet_latent` |
| (eps, latent, dit) | `DiT(dit_config_for(...))`，潛空間設定 | `latent_loss_fn(wrapper, schedule, ddpm_loss, ...)` | `ddpm_dit_latent` |
| (velocity, latent, dit) | 同上 | `latent_loss_fn(wrapper, None, 轉接後的 flow_loss, ...)` | `fm_dit_latent` |

`training_loss_fn` 對 VAE 回負 ELBO（`baselines.vae.negative_elbo_loss_fn`），對 GAN 家族報錯（GAN 有自己的迴圈）。null token 的索引
取自設定（`profile.unet.num_classes`），因為模型此時還沒建。損失放在登錄表而不是訓練腳本，是因為 `train.py` 與量訓練成本的
`train_cost.py` 必須用同一個損失。判斷目標的那一行必須在潛空間的分支裡：寫在外面的話，潛空間的速度模型會安靜地用 ε 損失訓練、
再被當成速度場去積分。

V9 快照：`snapshot_labels = arange(10).repeat_interleave(4)`（40 張，每類 4 張）；
`snapshot_noise` 的形狀是潛碼形狀或 `profile.data.image_shape`，只抽一次（種子 `figure|V9`），每個 epoch 重複使用；`snapshot_fn` 以
`profile.figures.vis_steps` 與 `vis_w`、一個 `manual_seed(0)` 的本地 generator、`x_init=snapshot_noise`
呼叫 `ddim_sample`（ε 模型）或 `euler_sample`（Flow），潛空間再 `wrapper.decode`，最後
`save_image_grid(from_uint8(to_uint8(images)), samples/{run_name}_s{seed}/epoch_{e}.png, nrow=4)`，
走與生成集合相同的量化路徑。


### 7.4 自編碼器：`scripts/train_ae.py`

潛空間配方的第一階段，也是 C-link 的解碼器。刻意不共用 `training.train()`：配方不同（Adam 而非 AdamW、30 epoch、無 EMA、
損失需要 μ 與 log σ²）。共用的是 `iter_batches` 與 `seed_everything`。

旗標：`--train-seed {0,1,2}`（預設 0）、`--gate`（只跑閘門不訓練）、`--smoke`。
`run_name = "ae_s{seed}"`（smoke 為 `smoke_ae_s{seed}`）。

訓練迴圈：

```python
seed_everything(args.train_seed); model = Autoencoder(profile.ae).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)          # 無 weight decay、無排程
data_gen = Generator("cpu").manual_seed(derive_seed(f"ae_data|s{seed}"))
noise_gen = Generator(device).manual_seed(derive_seed(f"ae_noise|s{seed}"))
for epoch in range(30):
    for images, _ in iter_batches(train_split, 128, generator=data_gen, drop_last=True):   # 標籤丟掉，無條件
        recon, mu, logvar = model(images, noise_gen)
        loss, parts = ae_loss(recon, images, mu, logvar, beta_kl=1e-4)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        if cfg.grad_clip is not None: clip_grad_norm_(model.parameters(), cfg.grad_clip)   # 主資料集目錄 1.0，其餘不裁
        optimizer.step()
```

smoke 時訓練集與測試集各取每類 32 張與 16 張。`grad_clip` 是 None 時不裁剪，那是 MNIST 與先導、研究目錄的自編碼器的訓練方式；
主資料集目錄的配方在 30 個 epoch 裡會偶發地被單一批次的巨大梯度打飛，所以那裡的 profile 補上擴散網路一直在用的 1.0。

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
- 最後執行 `run_gate`，把閘門的數字寫回摘要的 `gate`，並回傳它的退出碼。smoke 只寫 checkpoint，不寫 JSON、不跑閘門。
- `--gate` 不訓練：對既有的 checkpoint 重跑閘門，把 `gate` 寫回既有的摘要。

**重建閘門**（§5 Phase 3 任務 2）`run_gate(model, profile, device, train_seed)`：需要
`results/reference/real_ceiling.json`、`judge.json` 與 `checkpoints/judge.pt`。
`reconstruct()` 走 `encode → reparameterise → decode`（後驗取樣，因為取樣時解碼器拿到的是擴散
產生的碼）。兩個條件：

1. 對 `per_class_subset(train, 1000, seed=real_ceiling_subset_seed(0))` 重建後跑同一套 `tstr`
   （種子 `real_ceiling_tstr_seed(0)`），`tstr_gap = (ceiling_mean − gate_tstr) × 100 ≤ gate_tstr_pp`。
2. judge 讀重建後的測試集，`judge_gap = (judge_reference − judge_accuracy) × 100 ≤ gate_judge_pp`。

`passed` 是第 1 條成立，且第 2 條成立或 `gate_judge_enforced` 為假；`enforce_gate` 為真時沒過就回傳 1，否則只記錄、回傳 0。
門檻與兩個開關都讀 `AETrainConfig`（MNIST 1.0／0.5 pp 都擋；先導與研究目錄只記錄；主資料集目錄 TSTR 差 1.5 pp 會擋、judge 差只記錄，
第 2.3 節）。摘要的 `gate` 區塊記兩個差距、`thresholds_pp`、`judge_gap_enforced`、`tstr_gap_passed`、`judge_gap_passed` 與 `passed`，
哪一半沒過看得出來。閘門排除的是「第一階段丟掉太多資訊」這個替代解釋；失敗時印出 β_kl 與 epoch 數請作者決定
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

judge 用完整真實訓練集、20 epoch、batch 64、lr 1e-3 cosine、seed 12345；測試準確率低於 `min_test_accuracy`
（MNIST 99 %、主資料集目錄 80 %）時印 `FAIL` 並回傳 1（`enforce_min_accuracy` 為真時；先導與研究目錄只記錄）。存 `checkpoints/judge.pt`（`model`、`config`、`seed`）
與 `results/reference/judge.json`（`kind`、`test_accuracy`、`test_per_class`、`test_confusion`、
`train_accuracy`、`train_seconds`、`params`、`epochs`、`final_loss`、`epoch_losses`、`metadata`）。
**同一個 `train_classifier` 也是每格 TSTR 的分類器**，只差資料與種子；配方若有任何不同，
真實天花板就不是天花板。`load_judge` 集中處理載入並固定 `eval()`。

### 7.6 訓練產物與命名

| 產物 | 路徑 | 入版控 |
|---|---|---|
| 續跑點（擴散、VAE、GAN） | `checkpoints/{model}_s{seed}_last.pt` | 否 |
| 最終檔（EMA 在 `ema` 鍵） | `checkpoints/{model}_s{seed}.pt` | 否 |
| 自編碼器 | `checkpoints/ae_s0.pt`（MNIST 另有穩健性用的 `ae_s1.pt`） | 否 |
| judge | `checkpoints/judge.pt`（MNIST 另有 `judge_s1.pt`、`judge_f64.pt`、`pixel_pca.pt`） | 否 |
| 基底模型、組合配方、先導與主資料集目錄的變體的訓練摘要 | `results/train/{model}_s{seed}.json`、`results/train/ae_s0.json` | 是 |
| 有自己訓練的 §6 變體（含 CIFAR-10 的 E `cvae_bern_pixel_sigma`）的訓練摘要 | `results/phase8/ablation/train/{model}_s{seed}.json` | 是 |
| 逐步損失 | 摘要旁的 `{model}_s{seed}.csv` | 否（`.gitignore`） |
| 訓練途中快照 | `samples/{model}_s{seed}/epoch_{e}.png` | 否 |

摘要的路徑一律問 `registry.train_summary_path(name, seed)`：C-link 沒有自己的訓練，回 None；先導與主資料集目錄的變體
（`PILOT_VARIANTS`、`PRIMARY_VARIANTS`）放 `results/train/`；`VARIANTS` 裡沒有自己訓練的變體回傳基底模型的摘要；有自己訓練的放
`results/phase8/ablation/train/`。

### 7.7 VAE 與 GAN：`scripts/train_vae.py`、`training_gan.py`、`scripts/train_gan.py`

**VAE（設定 E 與它的變體）。** `train_vae.py --model` 接受 `cvae_bern_pixel` 與 `VARIANTS` 裡基底是它、有自己訓練的變體。
訓練走共用的 `training.train()`，只換兩件事：損失是每張影像的負 ELBO；設定是 `Profile.vae_train`（lr 1e-3、不裁梯度、`ema_decay = 0`，
所以 checkpoint 的 `ema` 就是最終權重，`evaluate.py` 讀 VAE 與讀擴散網路的方式相同）。

`baselines/vae.py` 放網路以外的一切：資料表示法（`to_unit`、`dynamic_binarise`、`dequantise`、`warp`／`unwarp`，由 `prepare_inputs`
決定編碼器看什麼、似然給什麼打分）；三種似然（`bernoulli_log_prob`、`continuous_bernoulli_log_prob`、`gaussian_log_prob`，
經 `reconstruction_log_prob` 分派）；`elbo_terms` 與 `negative_elbo_loss_fn`；IWAE（`importance_log_weights`、`iwae_log_marginal`，
十個類別以 `class_marginal` 邊際化）；`aggregate_posterior_kl`；以及閘門與保險絲用的 `posterior_mean_variances`、`active_units`、
`logit_percentile`、`degenerate_likelihood_flag`。

訓練完立刻算閘門 G-E(ii)（`gate_statistics`）：judge 讀後驗均值重建的測試影像的準確率（門檻 `GATE_JUDGE_ACCURACY = 0.99`）與
active units（Var_x[μ_j] > 0.01 的潛碼維度數，門檻 `GATE_ACTIVE_UNITS = 8`），外加保險絲：|ℓ| 的 99 百分位與每像素重建對數似然，
連續似然超過門檻時在摘要標 `degenerate_likelihood`，只標不擋。只有基底模型以閘門決定回傳碼（`enforced`），變體只記錄
（例如 d_z = 2 的變體不可能有 8 個 active units，那是它的設計）。`--likelihood [--iwae-k K]` 對已訓練的 checkpoint 算測試集的 ELBO、
IWAE-k 與聚合後驗 KL，寫到 `results/phase8/vae_likelihood/{model}_s{seed}.json`（不覆寫；k 不是協定的 1000 時檔名帶 `_k{k}`）；
`--gate` 對既有 checkpoint 重算閘門並寫回摘要。

**GAN（設定 F、F0 與它們的變體）。** `train_gan.py --model` 接受登錄表家族是 `gan`、而且不是「沒有自己訓練的變體」的名字；兩代的差別
全在 `GANConfig`（`registry.gan_config_for` 是 F0 走 `profile.gan2014`、其餘走 `profile.gan` 的唯一出處）。迴圈是
`training_gan.train_gan`，與 `training.train()` 的結構平行，差別在：

- 兩個最佳化器（`make_optimizer`：Adam 或 F0 的 SGD 動量），每次 G 更新前走 `n_dis` 次 D 更新；`apply_schedule` 套 F0 的學習率衰減與
  動量排程（`baselines/gan.py` 的 `learning_rate_at`、`momentum_at`）。預算以 G 的更新數計。
- 損失與正則在 `baselines/gan.py`：hinge、非飽和、minimax（只換 G 的損失）、R1、正交正則（後兩者預設關，只有消融變體打開）。
- 生成器 EMA；每個 epoch 一次 FD 探針（`FDProbe`：judge 特徵空間、`fd_probe_samples` 張、固定的 z），寫成 `fd_curve`；smoke 略過探針。
- 結束前 `recompute_standing_statistics`：把 EMA 生成器所有 BatchNorm 的 running statistics 換成 `standing_stats_batches` 批 z 上的累積平均。
- checkpoint 的 `model` 與 `ema` 只放生成器，所以 `load_ema_model` 讀 GAN 與讀其他網路相同；另有 `discriminator` 與 `optimizer_d`，
  最終檔另記 `standing_stats`。續跑點另存全域 RNG、資料循環器、兩條損失曲線與 `fd_curve` 的狀態。

閘門 G-F(iii) 由 `baselines.gan.fd_stability_statistics` 從 `fd_curve` 的最後 10 個 epoch 算出漂移量
B = |mean(後 5) − mean(前 5)| / mean，門檻 0.10；探針的 null（`reference.py --probe-null`）只當抽樣雜訊的上界，置換 p 值與原統計量
A = (max − min) / mean 一起記為資訊欄。結果寫進摘要的 `fd_stability`；訓練那一次一律回傳 0，只有 `--gate`（用既有摘要的 `fd_curve`
重算並寫回）才以回傳碼表示沒過。G-E(iii)、G-F(i)、G-F(ii) 看的是格位的 TRTS 與逐類 coverage，沒有程式判定，數字在格位的 JSON 裡。
這些門檻都是 MNIST 的值，在 CIFAR-10 的目錄只記錄。

---

## 8. 生成（`src/genlab/generate.py`、`scripts/sample.py`）

### 8.1 `generate_set`

```python
generate_set(sampler, *, sample_shape, n_per_class, batch_size, gen_seed, w, device,
             to_pixels=None, on_batch=None) -> (uint8 images, labels, generation)
```

`sampler` 符合 `SamplerFn` Protocol：`__call__(*, shape, labels, w, generator, device)`。
`sample_shape` 是取樣器工作的單張形狀（由 `registry.sample_shape` 給，第 8.4 節），批次維在這裡補。

```python
labels = balanced_labels(n_per_class, device)        # arange(10).repeat_interleave(n)，不打散
generator = torch.Generator(device).manual_seed(gen_seed)   # 一個 generator 跨全部批次
for start in range(0, len(labels), batch_size):
    chunk_labels = labels[start : start + batch_size]
    torch.cuda.synchronize(); t0 = perf_counter()
    samples = sampler(shape=(len(chunk_labels), *sample_shape), labels=chunk_labels, w=w, generator=generator, device=device)
    torch.cuda.synchronize(); seconds += perf_counter() - t0        # 只量取樣器那一段
    pixels = samples if to_pixels is None else to_pixels(samples)   # registry.pixel_transform：解碼或 [0,1]→[-1,1]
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
  `generation`、`git_commit`、`metadata`（`overwrite=True`）。`extra` 是只進 sidecar 的自由欄位：
  `evaluate.py` 寫 `knob`、`conditional`、`paired_across_knob`，以及 `gauss`／`gmm` 取樣器的 `fit` 紀錄。
- `load_generated(cell_id, root)`：`weights_only=True` 載入，`from_uint8` 後包成 `Split`，
  與真實資料同一條路徑。
- `generated_is_stale(cell_id, root)`：sidecar 缺失，或 sidecar 的 `git_commit` 與目前 `git rev-parse HEAD`
  不同。這是 §2.4 第 3 條的第二道防線：只刪 JSON 而留舊影像時，執行器看得出來。

### 8.3 `scripts/sample.py`

肉眼檢查用，只接受擴散模型。旗標：`--checkpoint`（必填）、`--model`（`DIFFUSION_MODELS` 加 `COMBINATION_MODELS`，預設
`ddpm_unet_pixel`）、`--sampler`（`matrix.DIFFUSION_SAMPLERS` 的八個，預設 ancestral）、`--steps`（預設：ancestral 用 T、其他 50）、
`--w`（預設 2.0）、`--out`（預設 `samples/grid_{sampler}{steps}_w{w:.1f}.png`）、`--smoke`。模型的 spec 沒列的取樣器直接拒絕：
ε 模型配 `euler` 會把 ε 當速度去積分，而影像看起來只是「比較糊」。祖先取樣的 `steps` 必須等於 T。
網路由 `registry.build_network(args.model, profile)` 建並 `load_ema_model`，取樣器走 `registry.diffusion_sampler`
（與 `evaluate.py` 同一個派工）；潛空間模型另載自編碼器，樣本經 `wrapper.decode` 解碼回像素。標籤
`arange(10).repeat_interleave(8)`，generator `manual_seed(0)`，`with timed()` 計時，
輸出先 `from_uint8(to_uint8(...))` 再 `save_image_grid(nrow=8)`（每列一個類別），最後印
`clip_stats(samples)`。

### 8.4 從 checkpoint 到取樣器：`registry` 與 `baselines/samplers.py`

`evaluate.py`、`figures.py` 與診斷腳本拿一個格位去生成時，走的是同一串登錄表函式：

1. `load_trained(name, train_seed, profile, device, smoke)`：先 `config_for` 套上變體的覆寫，再 `build_network` 加 `load_ema_model`
   載入 `checkpoint_path(name, seed, smoke)`（取樣與評估一律用 EMA 權重）。潛空間模型與 C-link 另以 `load_autoencoder` 載入
   `ae_s0.pt`；C-link 沒有自己的網路。回傳 `LoadedModel(spec, profile, network, wrapper)`，其中的 `profile` 就是寫進 metadata 的那一份。
   找不到 checkpoint 時的 `FileNotFoundError` 會說要先訓練誰。
2. `sample_shape(loaded)`：像素擴散是 `profile.data.image_shape`，潛空間是 `wrapper.latent_shape`，VAE 是 (d_z,)，GAN 是 (z_dim,)。
3. `pixel_transform(loaded)`：spec 的 `identity` 回 None，`decode_latent` 回 `wrapper.decode`，`unit_to_signed` 回 [0, 1] → [−1, 1]。
   最後這個必須存在：`to_uint8` 假設 [−1, 1]，把 [0, 1] 直接餵進去會得到半亮度的影像，而 `clip_fraction` 是 0、沒有任何錯誤訊息。
4. `build_sampler(cell, loaded, schedule, device=, fit_split=)` 回傳 `SamplerBuild(sampler, fit)`：取樣器不在 spec 的 `samplers` 裡就報錯；
   擴散家族交給 `diffusion_sampler`，GAN 是 `direct_sampler`，VAE 與 C-link 的 `prior` 是 `prior_sampler`，`gauss`／`gmm` 在這裡就地擬合
   事後密度（下面），`fit` 是擬合紀錄。

`diffusion_sampler(cell, model, schedule)` 把八個擴散取樣器包成 `SamplerFn` 的形狀，**`steps` 一律從 cell 傳進去**（漏掉的話 DDIM 會沿用
預設值，不同步數的格位就全部變成同一個設定，而每份結果看起來都很正常）：

| 取樣器 | 呼叫 | 每步網路呼叫 |
|---|---|---|
| `ancestral` | `ancestral_sample`；`cell.steps` 必須等於 T | 1 |
| `ddim` | `ddim_sample(steps=cell.steps)` | 1 |
| `ddimflow` | `ddim_sample(timesteps=flow_grid_timesteps(schedule, steps))`，格點只算一次 | 1 |
| `ddimmid` | `ddim_midpoint_sample(grid="ddim")` | 2 |
| `midflow` | `ddim_midpoint_sample(grid="flow")` | 2 |
| `euler` | `euler_sample` | 1 |
| `heun` | `heun_sample` | 2 |
| `midpoint` | `midpoint_sample` | 2 |

**一次前向的取樣器**（`baselines/samplers.py`）與擴散取樣器共用 `(shape, labels, w, generator, device)` 的呼叫，第三個引數是旋鈕值：

- `prior_sampler(decode)`：z = τ·ε，ε 從 generator 抽，解碼一次。同一個種子在不同 τ 下抽到同一批 ε，影像逐張配對。
- `direct_sampler(generator_net, z_distribution=)`：一次生成器前向。常態的 z 經 `truncated_normal_from_uniform(u, ψ)` 由均勻亂數反解成
  截斷常態（z = √2·erfinv((2u − 1)·erf(ψ/√2))，float64 計算、u 夾在 [2⁻²⁴, 1 − 2⁻²⁴]）。不用 Brock et al. 2019 的重抽樣，因為重抽樣讓每個 ψ
  消耗不同數量的亂數，跨 ψ 的配對就斷了；同一個 u 在任何 ψ 下符號相同、|z| 隨 ψ 單調。F0 的 z 是 U[−1, 1]，只接受 ψ = ∞。
- `density_sampler(decode, density)`：從擬合好的事後密度抽潛碼再解碼。它沒有旋鈕，cell id 裡的 `tau1.0` 只是讓文法只有一種形狀，所以
  旋鈕值不是 1.0 就報錯；它的樣本與 `prior` 的不配對，sidecar 的 `paired_across_knob` 記下這一點。

**事後密度**（`baselines/density.py`，Ghosh et al. 2020）：`posterior_means` 對整個訓練集算後驗均值（不取樣：在後驗樣本上擬合會把後驗的
變異數也算進密度）；`fit_class_gaussian` 每類一個全共變異高斯（加 `GMMConfig.ridge`，以 Cholesky 因子儲存）；`fit_class_gmm` 每類一個
`components` 分量的對角 GMM，k-means++ 初始化、EM `em_steps` 步、變異數下限 `variance_floor`，全程 float64。EM 的初始化種子是
`fit_seed(model, train_seed)`，編碼器輸入的資料表示法（例如動態二值化）用另一個種子 `fit|data|{model}|s{seed}`。擬合在生成時就地進行，
幾秒的事，不值得多一個快取檔與一條「快取是不是過期」的判斷。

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
  `bincount`；超過上界落入最後一箱。64 箱、0 到 `mem_hist_max`（MNIST 8，CIFAR-10 16），邊界一旦用過就不再更動。
- `calibrate(test_images, train_images, *, percentile, split_fraction, seed, bins, hist_max)`：
  以 `memorization|split` 的種子 `randperm` 測試集，前 `round(N · 0.5)` 張校準、其餘量測；
  `tau = quantile(cal_dist, 0.01)`；`null_rate = mean(meas_dist < tau)`；另回傳 `null_hist`、
  `calibration_count`、`measurement_count`，以及兩半合併的最近鄰距離分位數 `distance_quantiles`（0.5、0.99、0.999；
  訂 CIFAR-10 的 `mem_hist_max` 的規則讀它）。同一批影像既校準又量測的話 null 依定義恰好 1%，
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
- `count_training_gflops(run)`：同一個計數慣例，但不關梯度，所以數得到反向傳播（訓練成本用，第 9.8 節）。
- `efficiency_report(*, params, gflops_forward, nfe, train_seconds, gen_seconds, gen_seconds_per_image, params_ae=None, params_decoder=None, gflops_decoder=None, ae_train_seconds=None)`：
  自編碼器的四欄只有潛空間模型與 C-link 有值，其他是 None 而非 0。

### 9.5 `report.py`

`CELL_KEYS`（§4.8 的頂層鍵，測試直接比對）：`cell_id`、`model`、`axis`、`sampler`、`steps`、`w`、`knob`、`knob_value`、
`train_seed`、`valid`、`metadata`、`generation`、`tstr`、`trts`、`features`、`memorization`、`efficiency`，共 17 個。
一次前向的格位 `w` 是 None，旋鈕寫在 `knob` 與 `knob_value`（JSON 沒有無限大，ψ = ∞ 寫成 null，讀取端由 cell id 還原）。

- `feature_metrics(judge, generated, real_test, profile, *, labels=None, labels_source="conditioning")`：`embed` 兩個集合，`feature_stats`
  各自加 ridge，`fd = frechet_distance(mu_real, sigma_real, mu_gen, sigma_gen)`（真實測試集是參考），
  `prdc = prdc_per_class(..., k=5)`。
- `memorization_metrics(cell, generated, real_train, real_test, profile)`：**就地**呼叫 `calibrate`
  （0.2 秒，讓 `evaluate.py` 不依賴 `reference.py --sanity`；同函式同種子，數值必然一致），
  `n_nearest = 16 if cell.is_main(cfg) and cell.train_seed == 0 else 0`：旋鈕在主值（w_main、τ_main 或 ψ_main）、種子 0 的格位才記
  最近的 16 對，V12 讀它。
- `build_cell_report(cell, *, generation, tstr_block, trts_block, features, memorization, efficiency, metadata)`：
  `metadata = {**metadata, "end_timestamp": utc_timestamp()}`（在組裝那一刻重蓋；呼叫端的
  `metadata_block` 是在引數裡建好的，Python 先算引數再呼叫，那個時間戳落在評估之前）；
  `valid = generation["nonfinite_count"] == 0`。
- `evaluate_generated_set(cell, generated, *, generation, judge, real_train, real_test, profile, efficiency, metadata, conditional=True)`：
  先把 `generated` 搬到 judge 的裝置一次；順序 `tstr`（種子 `cell.tstr_seed`）→ `trts` →
  `feature_metrics`（`no_grad`）→ `memorization_metrics` → `build_cell_report`。`conditional` 為假（C-link 的 `prior`，標籤只是
  佔位）時 `tstr` 與 `trts` 是 None，逐類 PRDC 以 judge 對生成影像的預測分組，PRDC 區塊記 `labels_source = "judge"`。

### 9.6 `scripts/evaluate.py`

旗標：`--cell {cell_id}`（必填）、`--ablation`（消融格位，寫到 `results/phase8/ablation/cells/`）、`--smoke`。流程：

1. `cell = parse_cell_id(args.cell)`。格位必須在工作目錄的 `build_matrix`（加 `--ablation` 時是 `build_ablation_matrix`）裡，否則
   `SystemExit`：主矩陣的格位不能加 `--ablation`，消融的格位不能不加。把一個變體的格位寫進 `results/cells/` 會讓主表多一列，
   而且在永不覆寫的規則下之後也拿不掉。
2. `evaluation.mem_hist_max` 是 None 時 `SystemExit`（CIFAR-10 的上界要在第一格之前依規則訂下，第 2.3 節）。
3. `profile = registry.config_for(cell.model, get_profile(smoke))`：變體的覆寫套進去，寫進格位 JSON 的設定就是這一格實際用的設定。
   `schedule = NoiseSchedule(profile.schedule, device)`。
4. `loaded = registry.load_trained(cell.model, cell.train_seed, profile, device, smoke)`：模型與（潛空間、C-link 的）自編碼器。
5. `ensure_generated`：`generated/{cell_id}.pt` 與 sidecar 都在且不過期就沿用（讀回集合、sidecar 的 `generation` 與 `fit`）；否則以
   `registry.build_sampler` 組出取樣器，`generate_set(sample_shape=registry.sample_shape(loaded), to_pixels=registry.pixel_transform(loaded),
   n_per_class=images_per_class, batch_size=generation_batch, gen_seed=cell.gen_seed, w=cell.value)` 重生，`save_generated`（含 `extra`）後
   再 `load_generated` 讀回，走同一條 uint8 路徑。真實訓練集在這一步載入，`gauss`／`gmm` 拿它擬合。
6. `judge = load_judge(profile.classifier, checkpoints/judge.pt, device)`（judge 路徑不加 smoke 前綴）；載入真實測試集。
7. `train_seconds` 讀自 `registry.train_summary_path(model, seed)` 的 `total_seconds`（C-link 或檔案不存在時是 None）。
8. 有自編碼器的格位（潛空間與 C-link）另填 `params_ae`、`params_decoder`、`gflops_decoder`（對 `zeros(1, *latent_shape)` 計）與
   `ae_train_seconds`（讀 `results/train/ae_s0.json`）。解碼器每張影像只跑一次，不乘 NFE；併進 `gflops_forward` 會被多算 NFE 倍。
9. `efficiency_report(params=registry.sampling_params(loaded), gflops_forward=registry.probe_gflops(loaded, device), nfe=cell.nfe, ...)`：
   參數量與 FLOPs 量的是取樣時真正跑的網路（擴散網路、VAE 的解碼器、GAN 的生成器、C-link 的自編碼器解碼器），擴散網路在它實際跑的
   形狀上量。
10. `evaluate_generated_set(..., conditional=loaded.spec.is_conditional(cell.sampler))`，印摘要。
11. smoke 不寫；否則 `write_json(out_dir/{cell_id}.json, report)`，**預設 `overwrite=False`**，檔案已存在就 `FileExistsError`。

模組裡的 `build_sampler(cell, model, schedule)` 是 `registry.diffusion_sampler` 的薄包裝，保留給測試用。

### 9.7 特徵空間的穩健性：`eval/feature_spaces.py`、`scripts/rescore.py`（MNIST）

TRTS、FD 與 PRDC 都經過同一個 judge（第 5.6 節），一個結論可能只是那個網路的性質。`feature_spaces.py` 定義五個空間
（`ROBUST_SPACES`）：協定的 `judge`、同配方換種子的 `judge_s1`、特徵維度 64 的 `judge_f64`、另一個種子的自編碼器 `ae_s1`（編碼器的
後驗均值攤平；潛空間與 C-link 的影像是經 `ae_s0` 的解碼器產生的，在 `ae_s0` 的空間裡量它們等於讓考生自己出題）、真實訓練集像素的
前 128 個主成分 `pixel_pca`（`PixelPCASpace`，float64 投影，不經任何學習）。每個空間都是有 `embed(x)` 的 `nn.Module`，所以
`nn.classifier.embed` 與 `report.feature_metrics` 原樣適用；三個分類器空間另有 `forward`，TRTS 用得到。`feature_block` 是
`feature_metrics` 的同一個算式，只是真實測試集的特徵由呼叫端算好傳進來；`agreement` 以 `AGREEMENT_FD_RELATIVE` 與
`AGREEMENT_ABSOLUTE` 的容差比對協定 judge 的重打分與 cell JSON。

`rescore.py`（`--list | --dry-run | --run | --missing | --check`、`--space NAME`（可重複）或 `--all-spaces`、`--filter`、`--ablation`）只經
`generate.load_generated` 讀已存的集合：缺了就回報，絕不補生成（`evaluate.py` 在集合過期時會重生，而 sidecar 的 commit 早已與 HEAD 不同，
經它重算既慢又會因為 cell JSON 已存在而失敗）。紀錄寫到 `results/robustness/{space}/{cell_id}.json`，永不覆寫；一個空間裡真實測試集的
特徵只算一次；無條件的格位在每個空間都用協定 judge 的預測分組，讓特徵空間是唯一的變因。`--check` 在容差之內才通過，通過之前其他空間的
數字不該被讀。各空間的參考列由 `reference.py --robust-spaces` 產生（第 10.6 節）。

### 9.8 訓練成本：`eval/efficiency.count_training_gflops`、`scripts/train_cost.py`（MNIST）

記錄的 `total_seconds` 是 wall-clock，同一時段別的程式佔用機器也算在裡面，事後扣不掉。`train_cost.py` 給每個有訓練的配方
（`registry.trained_recipes()`）兩個不受那種佔用影響的數字，擺在記錄值旁邊，不取代它：

- **訓練 FLOPs**：`FlopCounterMode` 包住真正的訓練函式（`training.train` 或 `training_gan.train_gan`）跑 2 步與 4 步（`FLOPS_STEPS`），
  差的一半是一步的計算量，乘上預算的步數；取差是為了抵銷只做一次的計算（建網路、GAN 的 standing statistics）。`count_training_gflops`
  是不關梯度的 `count_gflops`，所以數得到反向傳播；損失取自 `registry.training_loss_fn`，與正式訓練同一個。
- **受控短跑**：同一個函式在新的子行程裡跑 `WARMUP_EPOCHS = 1` 個暖身加 `TIMED_EPOCHS = 3` 個計時 epoch，最快的計時 epoch 乘預算的 epoch 數
  是無干擾訓練秒數的估計（別的程式只會讓一個 epoch 變長，不會讓它變短）。

一批短跑的前後各量一次兩個錨點（`ANCHORS = ("cvae_bern_pixel", "ddpm_unet_pixel")`，前者的瓶頸在主機送核心、後者在 GPU）；任何一次
偏離它記錄種子的中位數 epoch 超過 `ANCHOR_TOLERANCE = 0.10`，整批不寫計時紀錄並以非零結束。短跑的 checkpoint 寫到暫存目錄（換掉
`training.CHECKPOINT_DIR` 這一個名字，兩個迴圈都經 `checkpoint_paths` 取路徑），每個配方結束就刪；這支腳本不寫 `checkpoints/`、
`results/train/`、`results/phase8/`，紀錄寫到 `results/train_cost/{flops,timing,batches}/`、永不覆寫；主行程不碰 CUDA，每次計數與短跑都在
自己的子行程裡。旗標：`--list | --dry-run | --run | --missing`、`--filter`；`--run` 只量 `--missing` 列出的缺口。

### 9.9 新取樣器的實作檢核：`eval/sampler_check.py`、`scripts/sampler_check.py`（主資料集目錄）

`ddimmid`、`ddimflow`、`midflow` 的格位開跑之前執行一次。三條判準針對「低雜訊端留下雜訊」這類缺陷：那種樣本的誤差可以很小，
只看誤差大小的檢查（「步數夠多時收斂到同一個解」）抓不到，所以量的是誤差的樣子。每一條都拿同一批初始雜訊下的參考解
（`ddimmid` 的 `REFERENCE_STEPS = 100` 步）來比：

1. 相鄰像素差的均方根（`neighbour_rms`）不高於參考解的 `NEIGHBOUR_BOUND = 1.02` 倍：殘留的雜訊是高頻的。
2. 把（樣本 − 參考解）對初始雜訊做最小平方，係數（`noise_coefficient`）不高於 `NOISE_BOUND = 0.01`：係數是正的就表示有一份初始雜訊沒被拿掉。
3. 二階取樣器的誤差（`rms_difference`）低於同一組格點、同樣呼叫次數的一階取樣器（`partner`：`ddimmid` 對 DDIM-2N、`midflow` 對 `ddimflow`-2N）。

要檢的情形由矩陣推出來（`cases`：三個取樣器在格位裡出現過的每一個步數，各配上兩個 w），不另外抄一份步數。模組不碰 GPU、不讀檔；
腳本用種子 0 的基準網路、每類 `IMAGES_PER_CLASS = 25` 張，取樣走 `registry.diffusion_sampler`（與格位同一條路），每個情形都以
`phase18|sampler_check` 的種子重開 generator，所以初始雜訊相同。紀錄寫到 `results/phase18/sampler_check.json`，已存在就在載入網路之前
拒絕；任何一條不過就以非零結束，`reproduce.sh` 因此停在矩陣階段之前。只在主資料集目錄執行（`--smoke` 除外）。

### 9.10 引導的診斷：`eval/guidance_branches.py`、`eval/guidance_vector.py`、`scripts/dit_guidance.py`（主資料集目錄）

矩陣外的量測，不訓練任何網路：用主資料集目錄的 `ddpm_unet_pixel` 與 `ddpm_dit_pixel`（各三個種子），以 DDIM-50 取樣，問「DiT 與 U-Net
在 guidance 下的差別來自哪裡」。定義與判讀規則住在兩個 `eval` 模組（不碰 GPU、不讀檔，腳本與 `aggregate.py` 共用，門檻只在那裡出現一次）；
取樣、評分與紀錄在腳本。

**分支（Phase 17，`guidance_branches.py`）。** `SWAP_WS = (2.0, 5.0)`。`swap_sets()` 給 24 組 `BranchSwap` 集合：先 12 組對照（同骨幹、
無條件分支取下一個種子），再 12 組跨骨幹；id 是 `swap_{cond}{i}_{uncond}{j}-ddim50-w{w}`，初始雜訊用條件網路的 `gen_seed`，所以每一組與
條件網路自己的純格位逐張配對。`GramAccumulator` 以 float64 累計一組向量兩兩的內積（每維平均、對影像平均）；引導向量就是一個條件預測減
一個無條件預測，所以任何一種配對的引導向量與它們之差的大小都能由這個矩陣算回來。內積在 `BRANCH_TIMESTEPS`（100 到 900 每 100）上取，
點來自真實測試影像加噪（每類 200 張）與每個網路自己的 DDIM-50 軌跡（每類 50 張）。判讀函式：`placement`（λ，0 像純 U-Net、1 像純 DiT）、
`controls_valid`（對照的 λ 平均要留在自己那一端的 `VALIDITY_BOUND = 1/3` 以內）、`attribution`、`leverage(w) = (w − 1)/(2w − 1)`。

**引導向量（Phase 18，`guidance_vector.py`）。** 全部在 `w_main`。量尺讀的是位置：兩個集合在 judge 特徵空間的 FD 是平方距離，
`axis_position` 由三個 FD 以餘弦定理算出一個集合在「引導軸」（條件網路 w = 1 的格位到它在同一個 w 的格位）上的位置與離軸量，被推動的
距離是 FD 的平方根；離軸量超過 `ON_AXIS_BOUND = 0.25` 就不算在軸上。把 FD 當線性距離讀會出錯：正中間的集合到兩端的 FD 都只有軸的四分之一，
`tests/test_guidance_vector.py::test_the_midpoint_of_the_axis_reads_one_half` 把這個例子釘成已知答案。`SweepAccumulator` 做類別掃描：
在同一批狀態上讓每個網路算十個類別的條件預測與一個無條件預測，無條件預測投影到類別預測的仿射包，引導向量拆成包內與包外兩份
（同一個正交投影的兩半，能量恰好相加）；十個類別預測幾乎相同時，相對於最大特徵值的判準會留下捨入誤差造成的假方向，所以另加一道
相對於預測長度的下限（`PROJECTION_RCOND`、`PROJECTION_NOISE`）。

**腳本。** `dit_guidance.py`（`--list | --dry-run | --check | --run | --missing`、`--filter`、`--smoke`）在主資料集目錄以外拒絕執行（`--smoke`
除外）。單位依執行順序是：Phase 17 的 `branch_units`（真實影像的分支紀錄、每個網路軌跡上的分支紀錄、12 組對照、12 組跨骨幹），接著
Phase 18 的 `vector_units`（既有集合的補記 `distances/stored.json`、類別掃描、移植（對照在前）、時間窗、時間窗集合之間的距離）。
`Gate` 由已有的紀錄算：跨骨幹的交換與移植要對照先通過有效性規則，移植與時間窗另要補記顯示兩個純模型被推動的距離分得開；`do_run` 在每個
單位開跑前重算一次，依規則不跑的單位不算缺，`--missing` 不印它們。補記同時重算每個已存集合對真實資料的 FD，與它的紀錄對不上就整份拒絕
（磁碟上的集合可能被別的執行換掉）。移植與時間窗用 `GuidanceTransplant`（第 6.2 節），交給 `ddim_sample` 的 w 一律是 1。`--check` 不寫
任何東西：把包裝退化成單一網路（同一個網路的移植、整段都開的時間窗對 `w_main` 的格位、整段都關的時間窗對 w = 1 的格位），一批影像要
逐像素重現已存的格位；`reproduce.sh` 在 `--run` 之前跑它。集合存在 `generated/phase17/`、`generated/phase18/`，評分用 `tstr`、`trts`、
`report.feature_metrics`（不含記憶化，那一塊需要矩陣格位），紀錄寫到 `results/phase17/dit_guidance/{branches,swaps}/` 與
`results/phase18/guidance_vector/{distances,sets,sweeps}/`，永不覆寫。

---

## 10. 參考值（`scripts/reference.py`、`scripts/model_report.py`）

`reference.py` 旗標：`--judge`、`--ceiling`、`--sanity`、`--floors`、`--binarise`、`--probe-null`、`--blur`、`--robust-spaces`、`--all`、`--smoke`。
`--all` 的實際執行順序是 **judge → ceiling → floors → sanity → binarise → probe_null → blur**（`main()` 裡逐旗標分派的順序；
`--robust-spaces` 不在 `--all` 裡），遇到第一個非零退出碼就停。judge 排第一，因為其他模式大多要載入 `checkpoints/judge.pt`；
`--floors` 不需要 judge。smoke 模式下各個模式都不寫 JSON。所有參考 JSON 以 `overwrite=True` 寫（它們是參考值，不是格位結果），
輸出都在工作目錄的 `results/reference/`，所以每個 CIFAR-10 目錄有自己的一份。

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
- `fd_noise_vs_real`：`rand(N, *image_shape) · 2 − 1` 的均勻雜訊（種子 `sanity|noise`）對真實測試集（應該大）。
- `prdc_real_vs_real`：同兩半的 `prdc_per_class`（應該接近 1）。
- `tau`、`null_rate`、`null_hist`、`calibration_count`、`measurement_count`：`calibrate(...)`，
  與 `report.memorization_metrics` 同函式同種子。
- `fd_floor`：對 n ∈ {500, 1000, 2000, 5000}（`2n > 測試集大小` 者跳過），各三次以
  `fd_floor|n{n}|d{draw}` 的種子取 `randperm[:2n]`，前 n 對後 n 的 FD；記 `mean` 與 `draws`。
  量的是 FD 隨 n 的系統性正偏差。
- `mem_hist_max_rule`：`calibrate` 回傳的最近鄰距離分位數裡第 `PilotConfig.mem_hist_quantile` 個，無條件進位成整數。CIFAR-10 的
  `config.CIFAR10_MEM_HIST_MAX` 就是照它在一個 commit 裡寫進去的（第 2.3 節）。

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

旗標：`--model`（必填，`DIFFUSION_MODELS` 之一）、`--match-unet`、`--smoke`。`build_model` 以 `registry.build_network` 建網路，
輸入形狀是潛碼（`(z_channels, image_size // 4, image_size // 4)`）或 `profile.data.image_shape`；量 `params` 與 `forward_gflops`。只有 `ddpm_unet_pixel`（→ `unet_params.json`）與 `ddpm_dit_pixel`
（→ `dit_matching.json`）會寫檔，其他模型只印不寫（§8 不產生計畫沒要的檔案）。

`match_dit(profile, target)`：`DIT_DEPTH_CANDIDATES = range(6, 16)`，d、heads、p 固定，對每個
depth 建 `DiT` 算 `params`、`deviation = (params − target) / target`、
`within_tolerance = |deviation| ≤ 0.10`、`gflops_forward`；`chosen` 是容差內偏差最小者，
沒有則回傳 1 並依 §5 提示改 d。只掃 depth 是刻意的：軸向 D 問的是「換骨幹」，不是「換一個調過的骨幹」。
`target` 讀自 `results/reference/unet_params.json` 的 `params`，是實測值而不是計畫的估計。

### 10.6 Phase 8、9 的參考值：`--binarise`、`--probe-null`、`--blur`、`--robust-spaces`

- `--binarise`（只在 MNIST 有意義；`reproduce.sh` 只在 MNIST 跑）→ `binarise_shift.json` 與 `binarise_ceiling.json`。設定 E 在動態二值化的
  資料上訓練，生成影像卻與灰階的真實資料比；這裡把「資料表示法本身」的偏差量出來：真實測試集動態二值化一次對灰階測試集的 FD／PRDC 與
  judge 準確率（E 的域偏移地板，`binarise_shift_row`），以及用動態二值化的真實訓練子集（與真實天花板同一批子集與種子）跑同一套 TSTR
  （E 的 TSTR 天花板）。兩者都只差「二值化」這一個變因。
- `--probe-null` → `probe_null.json`：GAN 的 FD 探針（`fd_probe_samples` 張對真實測試集）的 null 分布，每個假 epoch 獨立重抽真實影像。
  實際探針的 z 跨 epoch 固定，沒有這項抽樣雜訊，所以 null 只是抽樣雜訊的上界，不定 G-F(iii) 的門檻；它的 FD 均值是完美生成器在這個
  探針上的值，`train_gan.py` 讀它記成 `probe_fd_floor`。
- `--blur` → `blur_shift.json`：測試集以 `reference|blur|split` 分兩半，一半原樣當參考，另一半做 σ ∈ {0.5, 1, 1.5, 2} 像素的高斯模糊
  （逐通道），σ = 0 是同規模的 real-vs-real 基準（`blur_rows`）。讀表時用來判斷 judge 空間的 density 與 precision 對模糊怎麼反應。
- `--robust-spaces`（MNIST，不在 `--all` 裡）：以 `train_judge_network` 訓練 `judge_s1` 與 `judge_f64`（已存在就沿用：`results/robustness/`
  的紀錄綁在那一份 checkpoint 上，記著它的 SHA-256）、擬合像素 PCA，確認 `ae_s1.pt` 在，再把五個空間各自的參考列（真實天花板、
  模糊、二值化）寫到 `results/robustness/reference/{space}.json`；協定 judge 的參考列另與 `results/reference/` 的原檔比對
  （`protocol_agreement`），證明抽出來的共用函式沒有改變任何數字。

---

## 11. 矩陣與編排

### 11.1 `matrix.py`

`matrix.py` 不匯入登錄表，只放名字、文法、種子與矩陣；登錄表反過來讀它（第 1.5 節）。

**名字。** `DIFFUSION_MODELS`（四個擴散設定）、`PHASE8_MODELS`（`cvae_bern_pixel`、`cgan_sn_pixel`、`cgan_mlp2014_pixel`、
`ae_prior_latent`）、`MODELS` 是兩者相加；`COMBINATION_MODELS`（三個組合配方）自成一張表，不進 `MODELS`：MNIST 的矩陣、消融、
訓練成本的配方清單與既有的 F、V 圖都靠那幾個清單，加一個名字它們就全部跟著變。取樣器是 `DIFFUSION_SAMPLERS`（八個：ancestral、
ddim、euler、heun、midpoint、ddimmid、ddimflow、midflow）加 `ONE_SHOT_SAMPLERS`（prior、gauss、gmm、direct），共十二個；取樣器名只有
字母，cell id 才切得開（`ddimmid5` 是 ddimmid、5 步）。`MODEL_CALLS_PER_STEP = {heun: 2, midpoint: 2, ddimmid: 2, midflow: 2}`，
沒列的是一次。`TRAIN_SEEDS = (0, 1, 2)`。

**旋鈕。** `KNOB_BY_SAMPLER`：擴散取樣器的旋鈕是 w，`prior`／`gauss`／`gmm` 是 tau，`direct` 是 psi；旋鈕由取樣器決定，不是自由欄位。
`UNSHARPENED_KNOB_VALUE = {w: 1, tau: 1, psi: ∞}` 是每個旋鈕的恆等值（不做 CFG、模型自己的先驗、不截斷），也就是各家族的「未銳利化
操作點」；`main_knob_value(knob, cfg)` 給主值（w_main、τ_main、ψ_main）。

**軸向。** 軸向無法只從模型名或取樣器名推出來（`ddpm_unet_pixel` 配 ancestral 是基準，配 ddim 就是軸向 A），所以 §4.8 把對照表定為規範：

| 軸向 | (model, sampler) |
|---|---|
| baseline | (`ddpm_unet_pixel`, ancestral) |
| A（取樣器） | (`ddpm_unet_pixel`, ddim)、(…, ddimmid)、(…, ddimflow)、(…, midflow) |
| B（目標） | (`fm_unet_pixel`, euler)、(…, heun)、(…, midpoint) |
| C（空間） | (`ddpm_unet_latent`, ancestral)、(…, ddim) |
| D（骨幹） | (`ddpm_dit_pixel`, ancestral)、(…, ddim) |
| E | (`cvae_bern_pixel`, prior)、(…, gmm)、(…, gauss) |
| F、F0 | (`cgan_sn_pixel`, direct)、(`cgan_mlp2014_pixel`, direct) |
| C-link | (`ae_prior_latent`, prior)、(…, gauss)、(…, gmm) |
| BC、CD、BCD | (`fm_unet_latent`, euler)、(`ddpm_dit_latent`, ddim／ancestral)、(`fm_dit_latent`, euler)（`COMBINATION_AXIS_BY_MODEL_SAMPLER`） |

前八列在 `AXIS_BY_MODEL_SAMPLER`（21 項）。`axis_of(model, sampler)` 先把變體換回基底，再查兩張表。

**變體。** `Variant(base, profile_field, overrides, trained=True, resume_from=None)`：一個名字 = 一個基底模型 + 恰好一個被改掉的設定區塊。
`registry.config_for` 把 `overrides` 套在 profile 的 `profile_field` 區塊上，所以格位 JSON 的 `metadata.config` 完整描述了它跑的是什麼。
三張表：

- `VARIANTS`（§6 的消融，25 個，只在 MNIST 用）：E 的 d_z、β、似然與資料表示法（E-lik 五個，`E_LIK_VARIANTS`）、事後密度的分量數；
  C-link 的 K = 1 對角高斯；F 的 EMA、SN、n_dis、條件方式、正交正則；F0 的 R1、Adam、minimax。`trained = False` 的兩個
  （`cvae_bern_pixel_gmm30`、`ae_prior_latent_k1`）沿用基底的 checkpoint，只在取樣端改設定。
- `PILOT_VARIANTS`（先導的預算探針）：`ddpm_unet_pixel_b2`、`_b4`、`ddpm_dit_pixel_b2`、`_b4`，只覆寫 `train.epochs`（96、192），
  並以 `resume_from` 指名從哪個網路的 `_last.pt` 接著訓練。
- `PRIMARY_VARIANTS`（主資料集目錄）：`ddpm_unet_latent_b8`、`ddpm_dit_latent_b8`（`train.epochs = 384`，接著種子 0 的原配方訓練）與
  `ddpm_dit_latent_p2`（`dit.patch_size = 2`，從零訓練）。

`ALL_VARIANTS` 是三張表的合併：名字的解析（`known_models`、`base_model`、登錄表）讀它，會「列舉」變體的地方（消融矩陣、配方清單、
`reproduce.sh` 的消融階段）只讀 `VARIANTS`。

**cell id 與 `Cell`。** 文法是 `{model}-{sampler}{steps}-{knob}{value}-s{train_seed}`，正規表達式
`^(?P<model>[a-z][a-z0-9_]*)-(?P<sampler>[a-z]+)(?P<steps>\d+)-(?P<knob>w|tau|psi)(?P<value>[\d.]+|inf)-s(?P<seed>\d+)$`。
一次前向的取樣器 `steps` 寫 1。`format_knob_value`（`format_w` 是它的別名）把值印成最短的無損小數，一位不夠才用兩位（τ 的 0.85），
正無限大印成 `inf`；兩位也表示不了的值直接 `ValueError`：2.125 若印成 "2.12"，在永不覆寫的規則下會被當成另一格而靜默跳過。
`make_cell_id`、`parse_cell_id` 互為反函式；`_validate` 檢查模型名、取樣器、旋鈕與取樣器相符、一次前向的步數是 1。

`Cell(model, sampler, steps, w, train_seed)` 是擴散格位的建構法，`Cell.of(model, sampler, steps, knob, value, train_seed)` 是一般形式。
屬性：`cell_id`、`axis`、`knob`、`value`、`knob_value_json`（ψ = ∞ 寫成 null）、`gen_seed`、`tstr_seed`、`is_main(cfg)`，以及
`nfe = steps × 每步呼叫次數 × (2 if w ≠ 1 else 1)`（一次前向是 1）。`Cell.nfe` 是全專案 NFE 的唯一來源：`run_matrix.py --dry-run` 的估時與
格位的 `efficiency.nfe` 都由它來。

**種子函式**：`gen_seed`、`tstr_seed`、`fit_seed`、`real_ceiling_subset_seed`、`real_ceiling_tstr_seed`、`ae_scale_seed`、
`memorization_split_seed`（第 4.2 節）。

**矩陣。** `build_matrix(evaluation)` 依工作目錄的標記分派，執行、盤點與彙整都讀這一個：

| 目錄 | 函式 | 格數 | 組成 |
|---|---|---|---|
| 倉庫根目錄 | `build_main_matrix` | 153 | 擴散七族 108 格、Phase 8 的 E、F、F0、C-link 39 格、C-link 種子 1、2 的 6 格 |
| `runs/cifar10/` | `build_pilot_matrix` | 22 | 種子 0；四個擴散設定以 50 步確定性取樣器在 w ∈ {1, w_main}、E 與 F、C-link、四個預算探針 |
| `runs/cifar10_b2/` | `build_cifar10_study_matrix` | 150 | 三個種子；w 網格走 50 步的確定性取樣器，祖先取樣只有 w ∈ {1, w_main} |
| `runs/cifar10_primary/` | `build_cifar10_primary_matrix` | 301 | 下面說明 |

`build_main_matrix` 不看工作目錄（先導表外推研究成本時要它的組成），擴散的七族是：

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
```

之後是 E 的 τ 網格（`prior`）、E 的 `gmm`、F 的 ψ 網格、F0 在 ψ = ∞、C-link 種子 0 的三個取樣器，最後是 C-link 種子 1、2。

`build_cifar10_primary_matrix` 依期別**只往後附加**：已有 JSON 的格位由 `run_matrix.py` 靠 id 跳過，所以新格位只能接在最後，前面的 id 與
位置一個都不能動（各期的測試逐字釘住前面的 id）。依序是：

| 段 | 內容 | 格數 |
|---|---|---|
| 擴散設定的兩個協定取樣器 | 基準、Flow Matching、DiT、潛空間各在 50 步確定性取樣器（DDIM-50；Flow Matching 是 Euler-50）與 1000 步取樣器（祖先；Flow Matching 是 1000 步 Euler），w ∈ {1, w_main} | 48 |
| E 與 F | `cvae_bern_pixel_sigma` 的 `prior` 在 τ_main、`cgan_sn_pixel` 在 ψ_main | 6 |
| 網格 | w 網格（1 與 w_main 以外的四個值）走 50 步取樣器；基準 DDIM 與 Flow Matching Euler 的 10、20、100 步；E 的 τ 網格與 `gmm`；F 的 ψ 網格；C-link 三個取樣器 | 102 |
| `_phase17_integrator_cells` | Flow Matching 權重上的 Heun（步數是 `step_grid` 的一半，所以 NFE 與既有的 Euler、DDIM 格位相同），加上 w = 1 的 DDIM-10、Euler-10、Heun-5 對照 | 21 |
| `_phase17_combination_cells` | 三個組合配方各在 50 步確定性取樣器上掃整個 w 網格（1000 步取樣器不跑） | 54 |
| `_phase17_midpoint_cells` | Flow Matching 的中點法，步數同 Heun，加 w = 1 的最少步數 | 15 |
| `_phase18_integrator_cells` | 基準權重上的 `ddimmid`（步數同 Heun）、`ddimflow`（10、20 步）、`midflow`（5、10 步），各加 w = 1 的最少步數 | 33 |
| `_phase18_latent_dit_cells` | 兩個 b8 探針各在 DDIM-50 的 w ∈ {1, w_main}、種子 0；`ddpm_dit_latent_p2` 掃 w 網格、三個種子 | 22 |

一次前向的家族只在自己旋鈕的主值上有主表的一格，因為那個主值同時是恆等值：擴散設定要 w_main 與 w = 1 兩格才分別有「主表的點」與
「未銳利化點」，家族一格就兩者都是。1000 步的取樣器沒有網格格位，只有 w = 1 與 w_main。F0 不在任何 CIFAR-10 的矩陣裡。

`build_ablation_matrix` 是 §6 的 72 個消融格位：E 的變體在 τ_main 與 `ablation_tau` 各一格（種子 0），E-lik 五列改為 τ = 1 的 `prior` 與
`gmm`、三個種子；`cvae_bern_pixel` 的 `gauss` 與 `gmm30`；C-link 的 K = 1 三個種子；F 的 EMA 變體三個種子、其餘 F 變體種子 0，都在
ψ_main 與 `ablation_psi`；F0 的變體只在主值。它們寫到 `results/phase8/ablation/`，不進主表與主要的 F 圖。CIFAR-10 的目錄回空清單。
`cifar10_range_check_cells` 是研究目錄先跑的 24 格（四個 50 步族在 w ∈ {1, w_main}），`PILOT_STEPS = 50`。

### 11.2 `scripts/run_matrix.py`

不算任何指標，只決定哪些格位要跑並把每一格交給 `scripts/evaluate.py` 的**子行程**：
完成的判準是 `results/cells/{id}.json` 存在（檔案系統的事實，可續跑）、每格一個乾淨的行程
（CUDA 碎片與全域狀態不累積）、每格的 stdout 是它自己的紀錄。沒有覆寫模式。矩陣是工作目錄的 `build_matrix`，加 `--ablation`
時是消融矩陣（寫到 `results/phase8/ablation/cells/`）；checkpoint 的路徑問 `registry.checkpoint_path`。

`status(cell, smoke)`：`done`（JSON 存在）、`valid`（JSON 可讀且 `valid` 為真；讀不動算無效）、
`checkpoint`、`generated`（`.pt` 存在）、`stale`（`generated_is_stale`）。C-link 沒有自己的網路，checkpoint 一欄看 `ae_s0.pt`。
`is_missing(row) = not done or valid is False`：`valid: false` 算缺口，因為 `aggregate.py`
會排除它。`--filter GLOB` 用 `fnmatch` 對 cell id 篩選。`families` 依 (model, sampler) 分組。

四種互斥模式：

- `--list`：每格一列（axis、NFE、JSON 有效／無效／無、生成集 過期／有／無、權重 有／無），最後印總數與待處理數。
- `--missing`：每個缺口一列 `cell_id\t理由`（無效／缺權重／未評估）；矩陣完整時什麼都不印。
  這是唯一不印設定前言的模式。
- `--dry-run`（§2.4 第 2 條的成本閘門）：印狀態摘要與缺的 checkpoint；每個家族取 NFE 最高的格位
  為代表，`time_one_batch` 在協定的 `generation_batch` 上跑**一批**（經登錄表載入模型與取樣器，CUDA 同步計時），
  得每張影像每 NFE 的秒數；`gauss`／`gmm` 要先擬合事後密度，一批的時間不代表格位，回 None 不外推。以 `rate × 張數 × nfe`
  外推各家族待跑格位的 GPU 小時，評估的秒數取已完成格位的中位數（`measured_evaluation_seconds`；正值的紀錄少於 5 份才用
  `EVALUATION_SECONDS_FALLBACK = 40` 秒），印總計並提醒要寫進 CHANGELOG、另取成本許可才能 `--run`。
- `--run`：待跑格位分成 `ready`（有 checkpoint）與 `blocked`（缺，印出並跳過）；對每一格
  `subprocess.run([sys.executable, str(EVALUATE), "--cell", cell_id, *flags], check=False)`（`EVALUATE` 是 `evaluate.py`
  的絕對路徑，`--ablation` 時 `flags` 帶 `--ablation`）；
  非零退出碼記進 `failures` 但**不中止整批**，最後統一列出並以非零退出。

### 11.3 `scripts/reproduce.sh`

`set -euo pipefail`、`cd` 到倉庫根、`export PYTHONUTF8=1`（Windows 上 Python 被導向管線時預設
用 ANSI 代碼頁）。旗標 `--dry-run`（只列指令與估時）、`--from STAGE`（從某階段接到最後）、
`--dataset mnist|cifar10|cifar10_b2|cifar10_primary`（預設 mnist）。CIFAR-10 的三個值是 `runs/` 下執行目錄的名字：腳本 `cd` 進去、
`export GENLAB_DATASET=cifar10`（在錯的目錄裡執行的腳本因此直接失敗），腳本改從 `../../scripts/` 找。`run()` 印 `+ 指令`，非 dry-run
才執行；任何一步非零就停在那裡。

| 資料集 | 階段 |
|---|---|
| mnist | env → reference → ae → train → baselines → matrix → ablation → robustness → train_cost → figures → aggregate（11 個） |
| cifar10、cifar10_b2 | env → reference → ae → train → matrix → figures → aggregate（7 個） |
| cifar10_primary | env → reference → ae → train → matrix → diagnostics → figures → aggregate（8 個） |

各階段：

1. `env`：`env_check.py`。
2. `reference`：`reference.py --judge` → `model_report.py --model ddpm_unet_pixel` → `model_report.py --model ddpm_dit_pixel --match-unet` →
   `reference.py --ceiling` → `--sanity` → `--floors`，接著 `--binarise`（只在 MNIST；CIFAR-10 的 E 不做二值化）、`--probe-null`、`--blur`。
3. `ae`：`train_ae.py --train-seed 0`，再跑一次 `reference.py --floors`（`eps_latent` 要有 `ae_s0.pt`）。
4. `train`：最終 checkpoint 與訓練摘要都在就跳過，只有 `_last.pt` 就 `--resume`，否則從頭；`train_script_for` 依名字前綴挑
   `train_vae.py`（`cvae_`）、`train_gan.py`（`cgan_`）或 `train.py`。MNIST 是四個擴散設定 × 三個種子；先導是 `PILOT_RUNS`（種子 0 的
   六個配方加 `matrix.PILOT_VARIANTS` 的四個預算探針，各排在自己接續的網路之後）；研究目錄是 `STUDY_RUNS`（六個配方 × 三個種子）；主資料集目錄是
   `PRIMARY_RUNS`（每行「模型 摘要目錄」，依序訓練；`PRIMARY_SEED0_ONLY` 的兩個 b8 探針只訓練種子 0，依序是必要的，因為探針要接著
   origin 跑完之後的 `_last.pt`）。
5. `baselines`（MNIST）：E、F、F0 各三個種子，再算 E 的似然（JSON 已在就跳過）。
6. `matrix`：主資料集目錄在 `results/phase18/sampler_check.json` 不存在時先跑 `sampler_check.py`，然後 `run_matrix.py --run`。
7. `diagnostics`（主資料集目錄）：`dit_guidance.py --check`，再 `--run`。
8. `ablation`（MNIST）：變體與種子清單由一段 Python 從 `matrix.VARIANTS` 與消融矩陣列出（先去掉 Windows 管線寫出的 `\r`，否則每行最後一個
   種子的存在檢查會落空、已完成的網路被重訓）；訓練每個有訓練的變體，E-lik 另算 k = 100 的似然，最後 `run_matrix.py --ablation --run`。
9. `robustness`（MNIST）：訓練 `ae_s1`（重建閘門只記錄不擋）、`reference.py --robust-spaces`、兩個矩陣各 `rescore.py --run --all-spaces`、
   各 `--check`。
10. `train_cost`（MNIST）：`train_cost.py --run`；錨點沒過時只印一行，不中斷後面的階段。
11. `figures`：`figures.py`。`aggregate`：`aggregate.py`。

`--dry-run` 的估時只讀 `results/` 與 `figures/` 裡已記錄的秒數，沒有紀錄就說沒有。fresh clone 裡 `results/cells/` 是版控的，
已有 JSON 的格位會全部被跳過；要從零重現矩陣得先在一個說明理由的 commit 裡刪掉 `results/cells/` 與 `generated/`。

### 11.4 歸檔：不刪除，只搬移

不屬於任何矩陣的紀錄依作者的規則只搬不刪：同 id 已以解碼器均值重跑的 continuous Bernoulli λ 成像紀錄在
`results/phase8/ablation/superseded_lambda/`，其餘矩陣外的 MNIST 紀錄（舊主設定的 τ 掃描與 `gauss`、舊變體的格位、訓練摘要與似然）在
`results/phase8/archive/`，對應的生成集合在 `generated/superseded_lambda/` 與 `generated/archive/`，沒有任何圖索引的舊圖在 `figures/archive/`
（`utils` 的 `SUPERSEDED_LAMBDA_DIR`、`ARCHIVE_*` 常數）。`aggregate.py` 的消融表與 VAE 似然表把歸檔的格位與似然紀錄列出、標上「歸檔」，不併入矩陣內的列；λ 成像的舊紀錄只出現在 E-lik 的成像對照列（`e_lik_rendering_rows`），與矩陣裡同一格的均值成像並排。搬走的紀錄仍然要查得到，只是讀者要分得出它不屬於任何矩陣。

---

## 12. 表與圖

### 12.1 `scripts/aggregate.py`

只讀 `results/` 底下的 JSON 與 `figures/figures_log.json`；從不載入 checkpoint 或生成集。`main()` 先看工作目錄的標記檔分流：
`study = main` 或 `primary` 的 CIFAR-10 目錄走 `study_main`，`study = pilot` 走 `pilot_main`，其餘（倉庫根目錄）是 MNIST 的完整輸出。
分流放在最前面，是因為 CIFAR-10 的目錄有自己的列組與表，MNIST 那條路徑上的表與 README 區塊不屬於它們。

**MNIST（倉庫根目錄）的輸出：**

- `results/tables/all_cells.csv`：每格一列，含無效格位（有 `valid` 欄），32 欄由 `CELL_COLUMNS` 的 (標題, 點分路徑) 定義，
  `dig(cell, "a.b.c")` 取值。
- `results/tables/main_table.md` 與 `.csv`：主表列組是 `MAIN_TABLE_ROWS`（`MAIN_CONFIGURATIONS` 的五個擴散設定 baseline、A: ddim50、
  B: euler50、C: latent、D: DiT，加上 E 與 F），每列在自己旋鈕的主值上，對三個訓練種子取 mean ± std（樣本標準差；只有一個種子時不顯示 ±）。
  第二張表是 `UNSHARPENED_ROWS`（再加 F0 與 C-link 的三個先驗）在各自旋鈕的恆等值上。指標欄 TSTR、TRTS、FD、density、coverage、mem_rate；
  單值欄 params、GFLOPs/張、NFE、訓練秒數、生成秒數。`per_image_gflops = gflops_forward × nfe + (gflops_decoder or 0)`，解碼器不乘 NFE。
  CSV 把 mean 與 std 分成兩欄，欄名是 §4.8 的識別字。`.md` 與 README 的主表區塊由同一個 `main_table_body()` 產生，兩邊不可能長出不同的數字。
- 主表以外的表：`equivalent_w.{md,csv}`、`ablation.{md,csv}`、`vae_likelihood.md`、`unsharpened.csv`、`robustness.{md,csv}`、
  `train_cost.{md,csv}`。歸檔的紀錄列出但不進統計（第 11.4 節）。
- README 的兩個標記區塊 `<!-- aggregate:main-table -->` 與 `<!-- aggregate:measured-time -->` 之間的內容（`write_readme_blocks`）。
  README 只留標記，標記之間的數字由這裡寫入，這是 plan.md §2.2 第 10 條「README 不放結果數字，除非由 aggregate.py 產生」的實作方式。
- F 系列 PNG（`_save` 以 dpi 160 存），紀錄合併進 `figures_log.json` 的對應 id（不動 V 條目）。
- `figures/index.html` 與 `figures/portable.html`（後者把每張 PNG 內嵌成 base64 data URI，不入版控）。兩者都宣告 mobile viewport、
  無外部資源、無 JavaScript。
- stdout：`slow_epoch_warnings()`（某次訓練最慢的 epoch 超過中位數 1.3 倍時印一行）與 `slowed_throughout_warnings()`。

**CIFAR-10 的目錄：**

- `pilot_main`（先導）：`write_pilot_tables` 寫 `pilot.{md,csv}`（參考值與閘門、每個先導格位、預算探針、繼續條件、方向檢查、研究的
  GPU-小時外推；`.csv` 是長格式，每列一個數字或一個判定）與先導的 `index.html`。
- `study_main`（研究與主資料集目錄）：F 系列（輸入不齊的圖自己跳過）、`write_study_main_table` 寫 `main_table.{md,csv}`，主資料集目錄另有
  `integrator`、`combinations`、`dit_guidance`（Phase 17）與 `integrator_factors`、`latent_dit_controls`、`guidance_vector`（Phase 18）
  各一組 `.md`／`.csv`，最後是 `index.html`。這些表只在主資料集目錄、輸入齊備時才寫。
- 列組依目錄而定：研究目錄是 `CIFAR10_STUDY_ROWS`，主資料集目錄是 `CIFAR10_PRIMARY_ROWS`；擴散設定在主資料集目錄有兩列（1000 步取樣器與
  50 步確定性取樣器）。`main_configurations()` 給 F 系列用的五個主設定：主資料集目錄是 `CIFAR10_PRIMARY_MAIN_CONFIGURATIONS`（C 與 D 改用
  DDIM-50，因為 w 網格只在 50 步取樣器上），其餘目錄維持 `MAIN_CONFIGURATIONS`——先前各期產出的目錄保留它們產出時的行為。
  同理，`family_series_table()` 只在主資料集目錄把 E 對到 `cvae_bern_pixel_sigma`；`protocol_caption()` 只在主資料集目錄的圖說點名取樣器；
  `axis_groups()` 只在主資料集目錄多三個組合軸向。
- `study_budget_mismatch`：每格 `metadata.config` 記的 epoch 數與資料集要等於登錄表對那個模型給的值，不相符就拒絕產生主表。cell id 不帶預算，
  1× 的格位混進 2× 的表不會有任何錯誤訊息，這是分目錄之外的第二道保險。

**種子變異的統計。** 主表的但書與分得開／分不開的判讀用同一組函式：

- `pooled_seed_std`：各列的種子標準差合併成 s_p = √(Σ(n_i − 1)s_i² / Σ(n_i − 1))，回傳 (s_p, 自由度)。三個種子的 s 本身很不穩，合併後自由度
  大得多；代價是假設各配方的種子變異相同。
- `seed_std_interval`：s 的 95 % 區間（常態假設下的 χ² 區間；`chi2_quantile` 與 `_gamma_p` 自寫，不引 SciPy）。
- `minimum_resolvable_difference`：MRD = t(0.975, dof) · s · √(2/n)，dof 預設 2n − 2，t 值取自 `utils.T_975`。
- `contrast_threshold`：一般的線性對比門檻 t(0.975, dof) · s · √(Σc²/n)；Σc² = 2 時就是 MRD。交互作用（例如四個角的二階差）用它。

**F 系列。** `F_SERIES` 依圖號排列，`valid_cells()` 先排除 `valid: false`：

| id | 檔名 | 內容 |
|---|---|---|
| F1 | `guidance_sweep.png` | 六面板對 w：TSTR、TRTS、FD、density、coverage、泛化落差；五個主設定；誤差棒是種子 std；參考線來自 `real_ceiling.json` |
| F2 | `steps.png` | 對步數（log x）：TSTR、FD、每張生成秒數；ddim 與 euler 家族在 w_main |
| F3 | `quality_vs_compute.png` | TSTR 與 FD 對每張 GFLOPs（log x） |
| F4 | `confusion.png` | 五個主設定的 TSTR 與 TRTS 混淆矩陣（種子 0） |
| F5 | `per_class.png` | 逐類 TSTR／TRTS；judge 與天花板的逐類值為標記 |
| F6 | `loss_curves.png` | 各模型的 `loss_curve`，地板虛線由 `F6_FLOOR_KEY` 對到 `loss_floors.json` |
| F7 | `memorization_hist.png` | 主設定的 `memorization.hist` 疊在 `metric_sanity.json` 的 `null_hist` 上 |
| F8 | `fd_floor.png` | `fd_floor` 對 n |
| F9 | `coverage_tstr_all_families.png` | coverage 對 TSTR 的跨家族平面：三個旋鈕是否畫出同一條曲線 |
| F10 | `density_coverage_all_families.png` | coverage 對 density 的跨家族平面 |
| F11 | `budget_probe.png` | 只在研究目錄：預算探針 1×／2×／4× 對 TSTR 與 FD；F 系列裡唯一跨執行目錄讀取的圖（1× 的探針在先導目錄） |
| F12 | `integrator.png` | 只在主資料集目錄：Phase 17 的取樣器對 NFE |
| F13 | `combinations.png` | 只在主資料集目錄：組合配方與各角的 w 曲線，以及交互作用的門檻 |
| F14 | `dit_guidance.png` | 只在主資料集目錄：分支紀錄對 t 與每組交換 |
| F15 | `integrator_factors.png` | 只在主資料集目錄：Phase 18 的六個取樣器設定對 NFE（網路、格點、階數） |
| F16 | `latent_dit_controls.png` | 只在主資料集目錄：預算探針與三個潛空間配方的 w 曲線 |
| F17 | `guidance_vector.png` | 只在主資料集目錄：引導向量的診斷 |

冒煙模式（`--smoke`）呼叫 `use_smoke_outputs()`，表、F 圖、`figures_log.json` 與檢視頁改寫到 `results/tables/smoke/` 與 `figures/smoke/`，
README 不碰：正式位置的檔案是版控的紀錄，冒煙的輸出寫進去，下一個 commit 就會悄悄取代真的結果。

### 12.2 `scripts/figures.py`

只畫圖、不算指標；可讀 `results/cells/` 取索引與格位清單。每張圖的雜訊種子是 `derive_seed(f"figure|{figure_id}")`；
ε 模型的視覺化取樣器是 DDIM-50、Flow 是 Euler-50（`profile.figures.vis_steps`），除非那張圖在講取樣器本身。caption 是繁體中文，
寫進 `figures_log.json` 與 `index.html`，不燒進 PNG（matplotlib 預設字型沒有 CJK 字符）。

- `PROTOCOL_CELLS = registry.protocol_cells()`：每個模型的協定 (sampler, steps)。`is_protocol_cell` 另要求旋鈕在主值（w_main、τ_main、ψ_main）、
  `train_seed == 0`；旋鈕由 `cell_id` 反解而不讀 JSON 欄位，因為較早的格位 JSON 沒有 `knob` 鍵，ψ = ∞ 的 `knob_value` 又是 null。
- `pixel_shape(profile)`：一張影像的 (C, H, W)。所有 producer 都經這裡取形狀，同一支腳本才能在 MNIST 與 CIFAR-10 的目錄裡畫同一組圖。
- `labelled_grid`：把 (rows·cols, C, H, W) 排成帶座標軸標籤的一張圖（C = 1 走灰階、C = 3 走 RGB 畫布），`interpolation="nearest"` 保證放大
  時看到的仍是原始像素。`utils.save_image_grid` 是不放大、沒有文字的那一層，給 V1／V2／V3 這種純網格用。

`REGISTRY`（id → producer, 需要的輸入）：

| id | 內容 | 需要 |
|---|---|---|
| V1 | 主格位 10 類 × 8 張，取自**儲存的生成集**（不重新取樣） | `generated/` 的主格位 |
| V2 | 每個已評估格位的 10 × 6 縮圖 | `generated/` 的每格 |
| V3 | 真實測試影像與各模型主格位並排 | `generated/` 與真實測試集 |
| V4 | 固定 x_T × 一排 w，每模型一張 | 各 checkpoint |
| V5 | 同一 x_T 在四個步數：DDIM（基準）與 Euler（FM）兩塊 | 兩個 s0 checkpoint |
| V6 | 去噪軌跡，11 個快照；Flow 用 `V6_FLOW_STEPS = 100` 讓 t = 0, 0.1, …, 1 落在整數步 | 各 checkpoint |
| V7 | 四個模型共用一批雜訊（潛空間另抽同種子的不同形狀） | 四個 checkpoint |
| V8 | 自編碼器重建、絕對誤差、潛碼通道 | `ae_s0.pt` |
| V9 | 訓練途中快照，合併 `training.py` 寫的 PNG（那些 EMA 權重已不存在，無法重取樣） | `samples/` |
| V10 | 兩個端點的球面內插（slerp），DDIM 塊與 Euler 塊同端點 | 兩個 checkpoint |
| V11 | judge 判錯的影像，標「要求 → 判斷」；沒有錯誤時畫一張說明圖而不是省略檔案 | `trts.errors` 與生成集 |
| V12 | 主格位、種子 0 的最近 (生成, 訓練) 對 | `memorization.nearest` 與生成集 |
| V13 | 分支交換的樣本（Phase 17） | `generated/phase17/` 的交換集合 |
| V14 | 移植與時間窗的樣本（Phase 18） | `generated/phase18/` 的集合 |

`figure_ids` 依目錄決定要畫哪幾張：先導目錄只有 `PILOT_FIGURES = ["V2"]`（其他 V 圖的輸入在先導裡不存在，或不在先導要回答的問題裡）；
主資料集目錄是全部；倉庫根目錄與研究目錄是去掉 `PRIMARY_ONLY_FIGURES`（V13、V14）的其餘。

`--only ID` 只重畫一張並只更新 `figures_log.json` 的該 id（逐張更新而不是整份覆寫，其餘紀錄才留得住）；每條紀錄帶 `seed_key`、`seed`、
`seconds`、`profile`、`git_commit`、`requires`，`generated_at` 記在 log 的頂層。`--smoke` 把 V 圖與 log 寫到 `figures/smoke/`。

---

## 13. 測試（`tests/`）

`uv run pytest` 跑全部；`-m "not smoke"` 略過端到端冒煙（`test_smoke.py` 整個檔案標了 `pytest.mark.smoke`）。全部在 CPU、不下載資料
（少數需要已下載資料集的測試在缺檔時略過）。現在共 61 個測試檔，加上 `conftest.py`。第 13.2 節先列最早的 27 個，再列之後各期加的 34 個。
各測試檔的檔頭都寫著它守的是哪一件事，下面兩張表只是索引。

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
| `test_matrix.py` | 153 格（前 108 與前 147 個 id 逐字凍結）、id 唯一、每個 id 解析得回去、旋鈕值含 ∞ 的往返、`format_knob_value` 用最短的無損表示而拒絕兩位小數表示不了的值、NFE 的算法、恆等值 |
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
| `test_evaluate.py` | 步數來自格位、Euler 與 DDIM 的時間方向相反、祖先取樣步數不等於 T 時拒絕、smoke 目錄、一次前向的取樣器每批只呼叫網路一次 |
| `test_run_matrix.py` | 什麼算完成（含讀不動的 JSON）、`valid: false` 算缺口、絕不覆寫（已完成的格位不生子行程）、`--filter` |
| `test_floors.py` | `eps_floor` 在 σ² = 1 等於 mean ᾱ、σ² = 0 為 0、對座標平均而非對變異數平均；`velocity_floor` 在 σ² = 1 為 π/2、σ² = 0 為 0、逐 t 閉式、對路徑端點不對稱；`constant_fraction` 的門檻 |
| `test_figures.py` | V 圖登錄表涵蓋 plan.md 承諾的圖、V4 的欄是 w 網格加 0、視覺化取樣器、圖的雜訊種子由圖 id 推導、slerp 保範數、`labelled_grid` 的排列、`index.html` 的每個連結可達、caption 的跳脫 |
| `test_aggregate_final.py` | `main_table.csv` 欄名、README 的主表區塊與 `main_table.md` 逐字相同、慢 epoch 警告的門檻 |
| `test_cli.py` | 每支腳本 `--help` 建得起來 |
| `test_reproduce.py` | `reproduce.sh --dry-run` 依序列出 MNIST 的十一個階段、`--from` 從指定階段接到最後、未知階段被拒；三個 CIFAR-10 目錄各列出自己的階段與訓練清單（主資料集目錄的清單對到它矩陣裡的配方）；CIFAR-10 拒絕只屬於 MNIST 的階段與未知的資料集 |
| `test_smoke.py` | 見下 |

之後各期加的測試檔：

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
| `test_phase12_study.py` | Phase 12：標記檔、預算倍數、150 格的矩陣、兩期不混在同一個目錄 |
| `test_phase13_primary.py` | Phase 13：主資料集目錄的 profile、重訂的協定常數、基準 12 格 |
| `test_phase14_axes.py` | Phase 14：軸向 B 與 D 接在後面，前面的 id 不動 |
| `test_phase15_families.py` | Phase 15：軸向 C、E、F 接在後面，兩個家族的主表列 |
| `test_phase16_grids.py` | Phase 16：網格的 102 格與主表 |
| `test_phase17_followups.py` | Phase 17：Heun 與中點法、組合配方、矩陣只往後附加 |
| `test_dit_guidance.py` | Phase 17：分支交換、內積紀錄與判讀規則（第 9.10 節） |
| `test_phase18_samplers.py` | Phase 18：三個新取樣器與既有取樣器的等價關係、NFE 對齊 |
| `test_sampler_check.py` | Phase 18：取樣器檢核的三條判準有已知答案（第 9.9 節） |
| `test_phase18_latent_controls.py` | Phase 18：潛空間 DiT 的預算探針與 patch 2 變體建出的是它說的網路 |
| `test_guidance_vector.py` | Phase 18：引導向量的診斷，包裝不被引導兩次（第 9.10 節） |

### 13.3 `test_smoke.py` 的九條端到端

全部用冒煙 profile、CPU、把 `training.CHECKPOINT_DIR` 指到暫存目錄：

1. 基準 DDPM：斷言 smoke 排程真的到雜訊（`sqrt_alphas_cumprod[-1] < 0.01`；否則排程索引寫錯也會通過）；`training.train`；
   `load_ema_model` 後模型在 eval；透過 `load_script("evaluate").build_sampler` 建取樣器；
   生成集的形狀、dtype、有限性；存讀往返；訓練 smoke judge；TSTR；再生成一批 DDIM 並斷言
   它比祖先取樣快；`evaluate_generated_set` 的鍵等於 `CELL_KEYS`、`valid`、`axis == "A"`、
   FD 有限且非負、PRDC 在合理範圍、直方圖總和、`nearest` 筆數、`nfe`。
2. 潛空間：訓練自編碼器、包裝、潛碼形狀、編解碼形狀、以 `latent_loss_fn` 訓練、取樣、存下的影像是解碼後的像素 uint8、`axis == "C"`、
   `params_ae` 非 None。
3. Flow Matching：參數量與未改動的 `profile.unet` 逐位元相同；監視 `model.forward` 證明 Euler 的時間輸入是 float 且四步時恰為
   `[0, 250, 500, 750]`；`axis == "B"`、`nfe == steps × 2`。
4. DiT：同一份損失訓練；`model(x, t, y)[:3]` 等於 `model(x[:3], t[:3], y[:3])`（注意力不跨 batch 混合，否則 guidance 的串接會壞）；
   `axis == "D"`。
5. 以**協定** profile 斷言 DiT 與 U-Net 的參數量差在容差內。
6. 設定 E：共用迴圈訓練 VAE → 載入 EMA → `prior` 與 `gmm` 取樣 → 生成集合 → 完整評估；取樣器與像素轉換都問登錄表。
7. 設定 F：`train_gan` 幾次 G 更新 → 載入 G 的 EMA → 登錄表的 `direct` 取樣器（ψ = ∞ 與 ψ = 1）→ 生成集合 → 完整評估。
8. 三個組合配方：訓練 → 取樣 → 解碼 → 評估，全部經過登錄表。它們沒有自己的訓練或取樣程式，會出錯的只有「登錄表把哪個零件接給
   哪個名字」，而接錯不會拋例外。
9. `ddpm_dit_latent_p2`：在標記成 CIFAR-10 的暫存目錄裡訓練與取樣（patch 2 要潛碼邊長是偶數，MNIST 的 7×7 建不起來）；守的是變體對
   patch 的覆寫要蓋在潛空間 DiT 的設定之後，順序反了建出來的會是 patch 1 的網路。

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
   （第 7.1 節；CHANGELOG `2026-09-17-04`）；`peak_vram_bytes` 在 CPU 上是 None。
10. **`end_timestamp`** 在 Phase 7 之前寫出的 108 格 JSON 落在評估之前，
    `build_cell_report` 已修，但依 §2.4 第 3 條不為時間戳重跑格位（CHANGELOG `-74`）。
11. **MRD 的 t 值**：plan.md §4.7 第 8 項寫 MRD = t(0.975, 2n − 2)·s·√(2/n)。`aggregate.py` 在主表裡用的是合併 s 的自由度
    （各列 n − 1 的和，第 12.1 節），而 `utils.T_975` 只列到自由度 20；`t_critical` 對更大的自由度取自由度 20 的 2.086，比正確值大，
    所以門檻偏保守。這一點等作者決定，程式與已產生的表維持原樣。

---

## 15. 附錄

### 15.1 CLI 契約速查（§3.4）

```
uv run python scripts/env_check.py
uv run python scripts/model_report.py --model ddpm_unet_pixel                 # -> results/reference/unet_params.json
uv run python scripts/model_report.py --model ddpm_dit_pixel --match-unet     # -> results/reference/dit_matching.json
uv run python scripts/reference.py --judge | --ceiling | --sanity | --floors | --binarise | --probe-null | --blur | --all | --robust-spaces
uv run python scripts/train.py --model NAME --train-seed {0|1|2} [--resume]
uv run python scripts/train_ae.py [--train-seed {0|1|2}] [--gate]          # 預設 0；1 是穩健性空間的 ae_s1
uv run python scripts/train_vae.py [--model NAME] --train-seed {0|1|2} [--resume] [--likelihood [--iwae-k K] | --gate]
uv run python scripts/train_gan.py --model NAME --train-seed {0|1|2} [--resume] [--gate]
uv run python scripts/sample.py --checkpoint checkpoints/ddpm_unet_pixel_s0.pt --sampler ddim --steps 50 --w 2.0 [--out PATH] [--model NAME]
uv run python scripts/evaluate.py --cell ddpm_unet_pixel-ddim50-w2.0-s0 [--ablation]
uv run python scripts/run_matrix.py --list | --dry-run | --run | --missing [--filter GLOB] [--ablation]
uv run python scripts/rescore.py --list | --dry-run | --run | --missing | --check [--space NAME | --all-spaces] [--filter GLOB] [--ablation]
uv run python scripts/train_cost.py --list | --dry-run | --run | --missing [--filter GLOB]
uv run python scripts/sampler_check.py                                        # 只在主資料集目錄
uv run python scripts/dit_guidance.py --list | --dry-run | --check | --run | --missing [--filter GLOB]   # 只在主資料集目錄
uv run python scripts/figures.py [--only ID]
uv run python scripts/aggregate.py
bash scripts/reproduce.sh [--dry-run] [--from STAGE] [--dataset mnist|cifar10|cifar10_b2|cifar10_primary]
uv run pytest [-m "not smoke"]
```

每支腳本都接受 `--smoke`，開頭印完整設定，任何斷言失敗就非零退出。CIFAR-10 的腳本要在 `runs/<名字>/` 裡、以
`GENLAB_DATASET=cifar10` 執行（第 2.3 節）。`--model` 的範圍：

- `train.py`：四個擴散設定、先導的預算探針（`PILOT_VARIANTS`）、三個組合配方（`COMBINATION_MODELS`）、主資料集目錄的三個變體
  （`PRIMARY_VARIANTS`）；後三組在不屬於它們的目錄裡被拒（第 7.3 節）。
- `train_vae.py`：`cvae_bern_pixel`（預設）與它所有要訓練的變體，含 CIFAR-10 用的 `cvae_bern_pixel_sigma`。
- `train_gan.py`：登錄表裡家族是 GAN、而且要訓練的名字（F、F0 與它們的變體）。

`train_cost.py` 另有 `--worker-flops`、`--worker-time`、`--out`、`--batch-id` 四個隱藏旗標，是它自己開子行程時用的，不是給人下的。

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
`git_commit`、`metadata`；Phase 8 起另有 `knob {name, value, text}`、`conditional`、`paired_across_knob`（`gauss`／`gmm` 為假）與
`fit`（事後密度的擬合紀錄，其他取樣器是 null）。生成集本身 `generated/{cell_id}.pt` 只有 `images`（uint8）與 `labels`。

### 15.3 checkpoint 的鍵

| 檔案 | 鍵 |
|---|---|
| `{model}_s{seed}_last.pt` | `model`, `ema`, `optimizer`, `step`, `epoch`, `total_seconds`, `train_seed`, `data_generator_state`, `noise_generator_state`, `loss_curve_state`, `peak_vram_bytes` |
| `{model}_s{seed}.pt` | `model`, `ema`, `optimizer`, `step`, `epoch`, `total_seconds`, `train_seed` |
| GAN 的 `{model}_s{seed}_last.pt` | 上面那一行的鍵（`model`、`ema`、`optimizer` 是生成器的），加 `discriminator`, `optimizer_d`, `cycler_state`, `global_rng_state`, `loss_curve_d_state`, `fd_curve`, `epoch_seconds` |
| GAN 的 `{model}_s{seed}.pt` | `model`, `ema`, `optimizer`, `discriminator`, `optimizer_d`, `step`, `epoch`, `total_seconds`, `train_seed`, `standing_stats` |
| `ae_s{seed}.pt` | `model`, `config`, `scale_factor`, `train_seed` |
| `judge.pt` | `model`, `config`, `seed` |
| `judge_s1.pt`、`judge_f64.pt`（穩健性空間） | `model`, `config`, `seed`, `record` |

VAE 走共用的 `training.train`，所以它的 checkpoint 與擴散網路同一組鍵。`standing_stats` 是訓練結束後 `recompute_standing_statistics` 的紀錄：把 EMA 生成器所有 BatchNorm 的 running statistics 換成
`standing_stats_batches` 批 z 上的累積平均。EMA 平均的是權重，BN 的 running 統計量不跟著平均，所以要以最終權重另外重算；
沒有 BN 的 F0 這一項是 None。

### 15.4 取樣器的統一介面

```
ancestral_sample     (model, schedule, shape, labels, *, w, generator, device, x_init=None, on_step=None)
ddim_sample          (model, schedule, shape, labels, *, steps, w, generator, device, eta=0.0, x_init=None, on_step=None, timesteps=None)
ddim_midpoint_sample (model, schedule, shape, labels, *, steps, w, generator, device, grid="ddim", x_init=None, on_step=None)
euler_sample         (model,           shape, labels, *, steps, w, generator, device, x_init=None, on_step=None)
heun_sample          (model,           shape, labels, *, steps, w, generator, device, x_init=None, on_step=None)
midpoint_sample      (model,           shape, labels, *, steps, w, generator, device, x_init=None, on_step=None)
```

全部 `@torch.no_grad()`，全部回傳未 clamp 的張量，全部經 `guided_prediction` 取預測。`x_init` 對 ε 系（祖先、DDIM、`ddimmid`、
`ddimflow`、`midflow`）是 x_T，對 Flow Matching 系是 x_0；同一個高斯抽樣位在路徑的相反兩端。八個擴散取樣器名與這六個函式的對應
（`ddimflow` 是 `ddim_sample` 帶 `timesteps=flow_grid_timesteps(...)`，`ddimmid`／`midflow` 是 `ddim_midpoint_sample` 的
`grid="ddim"`／`"flow"`）在 `registry.diffusion_sampler`（第 8.4 節）。四個一次前向的取樣器（`prior`、`gauss`、`gmm`、`direct`）
共用 `(shape, labels, 旋鈕值, generator, device)` 的呼叫，也在第 8.4 節。

---

## 16. 各 Phase 新增了什麼

正文依模組組織，本節依時間組織：每個 Phase 在程式上加了什麼、寫在正文哪一節。v1.0（Phase 7 定案）的範圍是四個擴散設定、
三個取樣器（ancestral、ddim、euler）與 MNIST 的 108 格。每一期都只往後擴充：已有 JSON 的格位 id 與位置不動，先前各期的執行目錄保留
它們產出時的行為。各期的量測值在對應目錄的 `results/`，解讀在 CHANGELOG。

| Phase | 程式上新增的東西 | 正文 |
|---|---|---|
| 8 | 模型登錄表；設定 E（條件 VAE）、F（SN-GAN）、F0（2014 年的 MLP GAN）、C-link（`ae_s0` 加三種先驗）；四個一次前向取樣器與事後密度；旋鈕 τ、ψ 與 cell id 的旋鈕文法；主矩陣加到 147 格、72 格的消融矩陣與 25 個變體；`reference.py` 的 `--binarise`、`--probe-null`、`--blur`；`train_vae.py`、`train_gan.py` | 1.5、2.1、5.7、5.8、7.7、8.4、10.6、11.1 |
| 9 | C-link 補種子 1、2（主矩陣到 153 格）；五個特徵空間的穩健性（`feature_spaces.py`、`rescore.py`、`reference.py --robust-spaces`）；冒煙輸出改寫到 smoke 子目錄 | 9.7、10.6、11.1、12.1 |
| 10 | 訓練成本：`registry.training_loss_fn`、`count_training_gflops`、`train_cost.py` | 9.4、9.8 |
| 11 | CIFAR-10 先導：執行目錄的標記檔與 `GENLAB_DATASET`、`DataConfig`、`with_dataset_shapes`、`cifar10_profile`；CIFAR-10 的載入；先導矩陣 22 格與預算探針（`PILOT_VARIANTS`、`prepare_continuation`）；先導的表與只畫 V2；`reproduce.sh --dataset` | 2.3、3、7.2、11.1、11.3、12 |
| 12 | 標記檔的 `study` 與 `budget_multiplier`；三種子研究矩陣 150 格；合併的種子標準差、MRD、σ 的區間；研究目錄的主表與 F11；`figures.pixel_shape` 與 `labelled_grid` 不再寫死形狀 | 2.3、11.1、12.1、12.2 |
| 13 | 第三個期別 `primary` 與 `cifar10_primary_profile`（judge 門檻、自編碼器閘門、`grad_clip`、記憶直方圖上限由 CIFAR-10 的量測訂出）；主資料集矩陣的基準 12 格；每個擴散設定兩個協定取樣器 | 2.3、7.4、7.5、11.1、12.1 |
| 14 | 軸向 B 與 D 各 12 格接在後面（36 格） | 11.1 |
| 15 | 軸向 C 與 E（`cvae_bern_pixel_sigma`）、F 接在後面（54 格）；主表的十列 | 11.1、12.1 |
| 16 | 網格的 102 格（156 格），不訓練新網路；`main_configurations`、`family_series_table`、`protocol_caption` 依目錄分派 | 11.1、12.1 |
| 17 | Flow Matching 的 Heun 與中點法；三個組合配方（`COMBINATION_MODELS`、`ModelSpec.backbone`）；DiT 的引導分支診斷（`BranchSwap`、`guidance_branches.py`、`dit_guidance.py`）；矩陣到 246 格；三張表、F12 到 F14、V13 | 1.5、6.4、6.5、9.10、11.1、12 |
| 18 | 基準權重上的 `ddimmid`、`ddimflow`、`midflow`（`ddim_midpoint_sample`、`flow_grid_timesteps`）與它們的實作檢核（`sampler_check`）；`PRIMARY_VARIANTS`（兩個 b8 預算探針與 patch 2 的潛空間 DiT，`dit_config_for`）；引導向量的診斷（`GuidanceTransplant`、`guidance_vector.py`）；矩陣到 301 格；三張表、F15 到 F17、V14 | 5.4、6.4、7.3、9.9、9.10、11.1、12 |

**每一期都守的兩條。** 第一，矩陣只往後附加：`run_matrix.py` 以「JSON 存在」判定完成，而 JSON 永不覆寫，所以新格位插在中間會讓後面
所有格位的位置改變，而凍結 id 的測試（`test_matrix.py`、`test_phase1x_*.py`）會在第一時間擋下。第二，新期別換一個執行目錄而不是在
舊目錄裡改設定：cell id 不帶預算與資料集，兩期寫進同一個目錄就分不出來（第 2.3 節、`study_budget_mismatch`）。

