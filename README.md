# genlab

生成模型實作（MNIST 到 Phase 12，自 Phase 13 起以 CIFAR-10 為主）：一個 DDPM 基準，加四個單一變因軸向（DDIM 取樣器、Flow Matching
目標、潛空間擴散、DiT 骨幹），用同一套評估流程量測每項技術各自的貢獻；Phase 8 再把提案裡原本
只列為閱讀的兩個歷史基準——類別條件 VAE 與條件 GAN——用同一套流程評估，讓 VAE → GAN → 擴散
這條譜系的數字落在同一張表上（它們是不同的家族、不是單一變因，表格會這樣標）。完整設計、實驗協定
與階段規劃是 `plan.md`（它是規範文件）；Phase 8 的提案、查證與作者的決定是 `plan-vae-gan.md`；
每個數字怎麼來、當時怎麼解讀，全部在 `CHANGELOG.md`。Phase 11 在分支 `cifar10-pilot` 上用一個訓練種子
在 CIFAR-10 上跑先導，問這套研究值不值得在自然影像上重做；它的輸出全部在 `runs/cifar10/`，繼續條件事先訂在
`plan.md` §4.7 第 7 項，MNIST 的紀錄一份都不動。Phase 12 依那個先導的結果，在 `runs/cifar10_b2/` 用三個訓練種子、
兩倍訓練預算把同一套矩陣重做一次，並在主表裡報告這個設計分得開多大的差距（`plan.md` §4.7 第 8 項的 MRD）。
Phase 13 起 CIFAR-10 是主資料集：訓練預算、judge 的門檻、自編碼器的重建閘門與取樣器協定改由 CIFAR-10 的量測訂出
（`plan.md` §4.9 Phase 13），在 `runs/cifar10_primary/` 從基準 DDPM 重新開始，Phase 14 在同一個目錄加上軸向 B 與 D，
Phase 15 加上軸向 C 與 VAE、GAN 兩個家族，主表的四個軸向與兩個家族至此都在同一套協定下；Phase 16 在同一個目錄補上網格——
四個擴散設定的 50 步取樣器沿 w、DDIM 與 Euler 沿步數、VAE 的 τ 與 GAN 的 ψ、VAE 的 `gmm` 與 C-link——那個目錄的矩陣（156 格）至此補齊，
主表不變，網格進檢視頁的 F1、F2、F9、F10；
Phase 17 在同一個目錄做三個後續實驗——Flow Matching 權重上的兩個二階積分器（Heun 與顯式中點法）、
三個同時換兩個或三個變因的潛空間配方（`fm_unet_latent`、`ddpm_dit_latent`、`fm_dit_latent`）、
基準與 DiT 兩個引導分支的診斷——矩陣增為 246 格，主表仍不變，三者各有自己的表與圖；
Phase 18 接著做 Phase 17 留下的三個問題——基準權重上的三個取樣器（`ddimmid`、`ddimflow`、`midflow`），
讓網路、積分器的階數與取樣時走的訊雜比各有一對只差那一項的設定；潛空間 DiT 的兩個對照
（patch 2 的 `ddpm_dit_latent_p2`，與續訓到兩倍預算的 `ddpm_unet_latent_b8`、`ddpm_dit_latent_b8`）；
引導向量的診斷（移植、時間窗、類別掃描）——矩陣增為 301 格，主表仍不變，三者各有自己的表與圖；
MNIST 的紀錄凍結於 v1.3，留作飽和資料集的對照。

**以下各節寫的是哪個資料集。**「設計」「評估怎麼讀」、協定常數、「主表」「圖」與實測時間寫的是 MNIST 的協定與結果（凍結於 v1.3）。
Phase 13 起的主資料集 CIFAR-10 用同一套設計與指標，不同的地方是：影像是 3×32×32；軸向 C 的潛碼是 12×8×8；
設定 E 用高斯似然的 `cvae_bern_pixel_sigma`（Bernoulli 配二值化對彩色影像沒有意義）；不建 F0，也沒有消融、穩健性與訓練成本的表；
每個擴散設定在主表有 1000 步與 50 步兩個取樣器，w 的網格走 50 步的確定性取樣器（DDIM-50／Euler-50）；
訓練預算、judge 的門檻與自編碼器的重建閘門見 `plan.md` §4.9 Phase 13；TSTR 的差距對主表的 MRD 讀（`plan.md` §4.7 第 8 項）。
它的主表與圖不在本檔，在 `runs/cifar10_primary/results/tables/main_table.md` 與 `runs/cifar10_primary/figures/index.html`（見檔案地圖）。

## 設計：一個基準、四個軸向、一次只換一個變因；Phase 8 另加兩個家族

| 設定 | 相對於基準換掉的東西 | 比較對象 |
|---|---|---|
| 基準 DDPM | 不換。像素空間、U-Net 預測 ε、線性 β 排程、祖先取樣、T = 1000 | — |
| 軸向 A：DDIM | 只換取樣器。同一組權重、確定性取樣、較少步數 | 同權重的祖先取樣 |
| 軸向 B：Flow Matching | 只換訓練目標。同一個 U-Net 回歸線性路徑的速度，Euler 取樣 | 相同步數的 DDIM（目標、路徑與積分器一起換，差距不能只歸給目標） |
| 軸向 C：潛空間 | 只換操作空間。小型 KL 自編碼器壓成 4×7×7 的潛碼，DDPM 在潛碼上跑；三個種子共用同一個自編碼器 `ae_s0`，所以 ± 只量擴散階段 | 基準（同一個 U-Net 設定、同一個取樣器） |
| 軸向 D：DiT | 只換骨幹。patchify 的 Transformer 加 adaLN-Zero，像素空間；配的是參數量不是 FLOPs | 基準（同目標、同取樣器） |
| 設定 E：VAE（Phase 8） | 換一個家族，不是單一變因。類別條件的卷積 VAE，Bernoulli 解碼器配動態二值化的資料，d_z = 20，一次解碼器前向（continuous-Bernoulli 似然是 E-lik 的消融：它在恰為 0 的像素上沒有上界）；銳利化旋鈕是先驗溫度 τ，另有一個在後驗均值上擬合的逐類 GMM 取樣器。各家族的典型尺度，不配平參數 | 同一套協定下的每個設定，在各自的未銳利化點與旋鈕曲線上 |
| 設定 F：GAN（Phase 8） | 換一個家族。DCGAN 尺度的條件 GAN：spectral normalization、hinge、投影式判別器、生成器的 conditional BatchNorm 與 EMA，一次生成器前向；旋鈕是截斷閾值 ψ | 同 E |

Phase 8 另有兩個不進主表的診斷設定：F0（Goodfellow 與 Mirza 的 2014 年 MLP 條件 GAN，原版損失與 SGD，只在 ψ = ∞、三種子、無閘門）與 C-link（軸向 C 的同一個自編碼器換上 N(0, I)、逐類高斯、逐類 GMM 三種先驗，把「先驗」隔離成軸向 C 與兩階段 VAE 之間唯一的變因）。

四個擴散模型共用：MNIST 載入、類別條件與 classifier-free guidance（訓練時隨機丟標籤、取樣時
`out_u + w · (out_c − out_u)`，`w = 1` 即不加 guidance）、訓練迴圈、評估介面；E 與 F 共用資料載入
與評估介面（E 也用同一個訓練迴圈），沒有時間步也沒有 guidance。從零寫起：
網路、取樣器、損失、指標都在本倉庫裡，只用 PyTorch 的基本層；Phase 8 的 spectral normalization、
條件 BatchNorm、continuous-Bernoulli 對數密度、ELBO 與 IWAE、截斷常態的反 CDF、逐類高斯與 GMM 的 EM
也一樣自己寫（不用 `torch.distributions`）；沒有任何預訓練權重
（指標用的特徵抽取器是本專案在真實 MNIST 上訓練的分類器）。

## 評估怎麼讀

- **TSTR**（主指標）：用生成集合訓練一個分類器，在真實測試集上算準確率；同一套配方跑在真實
  訓練子集上得到「真實天花板」。MNIST 上 TSTR 接近飽和，**任何 TSTR 差距只能對三個訓練種子的
  std 讀**，單一種子的差距是暫定觀察、不是發現（`plan.md` §4.7 第 1 項）。E 訓練在動態二值化的
  資料上，參考列另給二值化訓練影像的 TSTR 天花板，與二值化測試集在 judge 空間的域偏移地板。
- **TRTS**：judge（看過完整真實訓練集的分類器）讀生成影像的準確率，問的是「像不像要求的那個數字」。
- **FD 與 PRDC**（density = fidelity、coverage = diversity）：量在 judge 的 256 維特徵空間裡，
  **只在本專案內部可比**，不能與論文的 Inception-FID 或 DINO 數字比較；FD 的有限樣本地板見參考列。
- **mem_rate**：生成影像到訓練集最近鄰的距離低於 τ_mem 的比例，τ_mem 是真實測試影像同一距離的
  第一百分位（半分校準）。它是 train-set proximity rate，會被 guidance 混淆：w 越大樣本越往類別的
  典型樣貌靠，而典型樣貌本來就坐在訓練集最密的地方，所以它的變化與抄襲無關。
- **效率**：參數量、單次前向的 FLOPs、NFE、訓練秒數、生成秒數。軸向 C 的自編碼器另列；
  軸向 D 配的是參數量，FLOPs 與實測時間都在表裡；E 與 F 是各自家族的典型規模，不配平到
  U-Net，參數量與 FLOPs 照記。訓練秒數是 wall-clock，含同一時段其他程式的佔用；Phase 10 另給每個有訓練的
  配方不受佔用影響的訓練 FLOPs 與受控短跑的估計，並標出整段變慢的記錄（`results/tables/train_cost.md`），記錄值本身不改。
- **VAE 的似然**（只在 E 家族內報，`results/tables/vae_likelihood.md`）：測試集的 ELBO 與
  IWAE（k = 1000）。數字只在同一種資料表示法內可比：Bernoulli 配動態二值化的 NLL 可與文獻對照，
  continuous Bernoulli 在灰階資料上的值沒有上界；不用 Parzen window。
- **等效 w**（`results/tables/equivalent_w.md`）：三個旋鈕 w、τ、ψ 的值不互相比較。對 E 的每個 τ
  與 F 的每個 ψ，在基準 DDPM 沿 w 的種子平均 coverage 曲線上分段線性反插出取到同一個 coverage 的 w；
  這是旋鈕之間唯一的換算。
- **未銳利化操作點**（`results/tables/main_table.md` 的第二張表、`unsharpened.csv`）：每個家族放回自己旋鈕的
  恆等值（擴散 w = 1、E 與 C-link τ = 1、F 與 F0 ψ = ∞），主表的擴散列在 w = 2 是銳利化過的點；
  表下一行由數字算出擴散設定由 w = 1 到 w = 2 的 TRTS 與 coverage 變化。
- **特徵空間的穩健性**（`results/tables/robustness.md`，Phase 9）：協定的 judge 空間仍是每張表的定義；
  兩個矩陣已存的生成集合另在四個空間裡重打分（換種子的 judge、64 維特徵的 judge、另一個種子的自編碼器、
  像素的主成分），比的是次序（Kendall τ-b），FD 的數值只在同一個空間之內可比。

協定常數：三個訓練種子（0、1、2），數字一律報 mean ± std；guidance 的主權重 `w_main = 2` 是
事先固定的，另外掃 `w ∈ {1, 1.5, 2, 3, 5, 8}`；Phase 8 的旋鈕同樣事先固定：VAE 的
τ ∈ {0.5, 0.7, 0.85, 1.0, 1.2}（主值 1.0）、GAN 的 ψ ∈ {0.5, 1.0, 1.5, 2.0, ∞}（主值 ∞）；
每格 10,000 張生成影像（每類 1,000）；主矩陣共 153 格（Phase 8 前 108 格、Phase 8 後 147 格，Phase 9 補 C-link
的種子 1、2；`plan.md` §6），另有 72 格消融放在 `results/phase8/ablation/`：每個變體改基底的一個設定（E-lik 把似然
與資料表示法一起換，`cgan_sn_pixel_nosnns` 同時拿掉 spectral norm 並換損失）；E-dz、E-beta 與 F 系的變體取主值與
`ablation_tau = 0.7`／`ablation_psi = 1.0` 兩點，E-lik、E-gate、C-cov 與 F-r1 只取主值；E-lik、C-cov 與 F-ema 各三個種子，其餘只有種子 0。
結果的解讀住在 `CHANGELOG.md` 的 phase 條目裡，本檔不下判斷。

## 環境

單張 GeForce RTX 5070（Blackwell，compute capability 12.0 / `sm_120`，12 GB）。
Blackwell 需要 CUDA 12.8 以上，因此 torch 與 torchvision 一律取自 `cu128` index；
為較舊 CUDA 編譯的 wheel 會在第一次啟動核心時失敗。

```
uv sync
uv run python scripts/env_check.py
```

`env_check.py` 若沒看到 `sm_120` 或 CUDA 不可用就會非零退出。實測解析版本：
Python 3.12.13、torch 2.11.0+cu128、torchvision 0.26.0+cu128。

## 指令

完整的 CLI 契約在 `plan.md` §3.4；每支腳本都接受 `--smoke`（小型設定；腳本仍讀真實 MNIST，但表、圖與訓練日誌
寫到各自的 smoke 子目錄、不碰正式輸出；只有 pytest 的冒煙測試跑在合成資料上）。

```
uv run python scripts/env_check.py
uv run python scripts/model_report.py --model ddpm_unet_pixel                 # → results/reference/unet_params.json
uv run python scripts/model_report.py --model ddpm_dit_pixel --match-unet     # → results/reference/dit_matching.json
uv run python scripts/reference.py --judge | --ceiling | --sanity | --floors | --binarise | --probe-null | --blur | --all | --robust-spaces   # --robust-spaces 是 Phase 9，不在 --all 裡
uv run python scripts/train.py --model ddpm_unet_pixel --train-seed 0 [--resume]
uv run python scripts/train_ae.py --train-seed 0 [--gate]                     # Phase 9 另訓練種子 1（穩健性空間 ae_s1）
uv run python scripts/train_vae.py --model cvae_bern_pixel --train-seed 0 [--resume] [--likelihood [--iwae-k K] | --gate]   # Phase 8，也接 §6 的變體；--gate 只重算 G-E(ii) 與保險絲
uv run python scripts/train_gan.py --model cgan_sn_pixel --train-seed 0 [--resume] [--gate]            # Phase 8，也接 cgan_mlp2014_pixel 與消融變體；--gate 只重算 G-F(iii)
uv run python scripts/sample.py --checkpoint checkpoints/ddpm_unet_pixel_s0.pt --sampler ddim --steps 50 --w 2.0 [--out PATH] [--model NAME]
uv run python scripts/evaluate.py --cell ddpm_unet_pixel-ddim50-w2.0-s0 [--ablation]
uv run python scripts/run_matrix.py --list | --dry-run | --run [--filter GLOB] | --missing [--ablation]
uv run python scripts/rescore.py --list | --dry-run | --run | --missing | --check [--space NAME | --all-spaces] [--filter GLOB] [--ablation]   # Phase 9：只讀已存的集合
uv run python scripts/train_cost.py --list | --dry-run | --run | --missing [--filter GLOB]   # Phase 10：訓練 FLOPs 與前後有錨點的受控短跑
uv run python scripts/dit_guidance.py --list | --dry-run | --check | --run | --missing [--filter GLOB]   # Phase 17 與 18：DiT 的引導分支與引導向量的診斷，只在 runs/cifar10_primary/ 執行；--check 不寫任何檔
uv run python scripts/sampler_check.py                                        # Phase 18：三個新取樣器的實作檢核，格位開跑前做一次，只在 runs/cifar10_primary/ 執行
uv run python scripts/figures.py [--only ID]                                  # V 系列圖，figures/figures_log.json
uv run python scripts/aggregate.py                                            # results/tables/*、F 系列圖、figures/index.html、本檔的兩個區塊
bash scripts/reproduce.sh [--dry-run] [--from STAGE] [--dataset cifar10|cifar10_b2|cifar10_primary]   # CIFAR-10：先導在 runs/cifar10/、三種子研究在 runs/cifar10_b2/、主資料集在 runs/cifar10_primary/
uv run pytest [-m "not smoke"]
```

CIFAR-10 用同一批腳本，工作目錄換成 `runs/cifar10/`（先導）、`runs/cifar10_b2/`（三種子研究）或
`runs/cifar10_primary/`（Phase 13 起的主資料集），由那裡的 `dataset.json` 標記資料集、期別（`study`）與訓練預算倍數
（`budget_multiplier`）；並設 `GENLAB_DATASET=cifar10`：在錯的目錄裡執行時腳本直接報錯，而不是讀 MNIST、覆寫 MNIST 的紀錄。
三個執行目錄分開的理由是 cell id 不帶預算、也不帶 judge——同一個目錄裡，別期的格位會被當成本期的沿用。例如：

```
cd runs/cifar10
GENLAB_DATASET=cifar10 uv run python ../../scripts/train.py --model ddpm_unet_pixel_b2 --train-seed 0
GENLAB_DATASET=cifar10 uv run python ../../scripts/run_matrix.py --missing
```

在先導的目錄 `runs/cifar10/`，`train.py` 另接受四個預算探針 `ddpm_unet_pixel_b2`、`ddpm_unet_pixel_b4`、`ddpm_dit_pixel_b2`、
`ddpm_dit_pixel_b4`（最後一個是 Phase 12 加的），它們從前一個網路的 `_last.pt` 接著訓練；`run_matrix.py` 跑的是先導矩陣，
`aggregate.py` 只寫先導表與先導的檢視頁，`figures.py` 只畫 V2。研究與主資料集的目錄寫各自的主表與檢視頁，V 系列與 F 系列都畫。

## 主表（MNIST，凍結於 v1.3）

由 `scripts/aggregate.py` 從 `results/` 產生，與 `results/tables/main_table.md` 逐字相同；
標記之間的內容不手動編輯（`plan.md` §2.2 第 10 條、§2.3 第 4 條）。

<!-- aggregate:main-table -->
數字為三個訓練種子的 mean ± std；只有一個種子時不顯示 ±。
擴散設定在 w = 2 上；E（VAE）在 τ = 1、F（GAN）在 ψ = ∞（不截斷）上，各是自己家族的未銳利化點。
三個旋鈕的值不互相比較，比較的是同一套協定下的指標（plan.md §4.2）；E、F 與擴散模型
不配平參數量，是各自家族的典型規模（§1.2）；訓練預算則相同（§4.5）。

指標的注意事項（plan.md §4.7 第 3 項）：FD 與 PRDC 量在本專案自己訓練的 MNIST 分類器的
256 維特徵空間裡，只在本專案內部可比，**不能**與論文的 Inception-FID 或 DINO 數字比較。
`mem_rate` 稱為 train-set proximity rate：CFG 的 w 越大，樣本越靠近訓練集的密集區，
所以它會隨 w 上升，原因與抄襲無關（§4.7 第 4 項）。

| 設定 | 旋鈕 | TSTR | TRTS | FD | density | coverage | mem_rate | 參數 | GFLOPs/張 | NFE | 訓練秒數 | 生成秒數 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (n=3) | w = 2 | 0.9736 ± 0.0014 | 0.9999 ± 0.0001 | 28.00 ± 1.56 | 1.029 ± 0.014 | 0.888 ± 0.001 | 0.0056 ± 0.0009 | 12,517,761 | 5647.2 | 2000 | 1683 | 4884 |
| A: ddim50 (n=3) | w = 2 | 0.9711 ± 0.0005 | 0.9999 ± 0.0001 | 33.26 ± 0.46 | 1.036 ± 0.012 | 0.858 ± 0.004 | 0.0073 ± 0.0002 | 12,517,761 | 282.4 | 100 | 1683 | 253 |
| B: euler50 (n=3) | w = 2 | 0.9701 ± 0.0014 | 1.0000 ± 0.0000 | 36.82 ± 0.48 | 1.056 ± 0.007 | 0.858 ± 0.005 | 0.0064 ± 0.0005 | 12,517,761 | 282.4 | 100 | 1738 | 252 |
| C: latent (n=3) | w = 2 | 0.9715 ± 0.0036 | 0.9995 ± 0.0002 | 11.99 ± 0.20 | 1.217 ± 0.009 | 0.921 ± 0.002 | 0.0084 ± 0.0005 | 12,521,220 | 417.8 | 2000 | 530 | 394 |
| D: DiT (n=3) | w = 2 | 0.9708 ± 0.0015 | 1.0000 ± 0.0001 | 64.26 ± 3.95 | 1.048 ± 0.005 | 0.808 ± 0.005 | 0.0075 ± 0.0008 | 12,103,172 | 6970.8 | 2000 | 2402 | 6477 |
| E: VAE (n=3) | τ = 1 | 0.9466 ± 0.0157 | 0.9850 ± 0.0034 | 28.65 ± 2.69 | 1.127 ± 0.017 | 0.889 ± 0.007 | 0.0139 ± 0.0025 | 1,784,357 | 0.0294 | 1 | 75 | 0.19 |
| F: GAN (n=3) | ψ = ∞ | 0.9788 ± 0.0010 | 0.9938 ± 0.0003 | 4.98 ± 0.32 | 0.841 ± 0.007 | 0.897 ± 0.002 | 0.0020 ± 0.0005 | 2,283,265 | 0.107 | 1 | 380 | 0.41 |

## 未銳利化操作點

每個家族在自己旋鈕的恆等值上（plan.md §4.2）：擴散設定 w = 1（不做 CFG）、E 與 C-link τ = 1（模型自己的先驗）、
F 與 F0 ψ = ∞（不截斷）。主表的擴散列在 w = 2 是銳利化過的點，與 F 的 ψ = ∞ 不是同一種操作點；
這張表把所有家族放回各自的未銳利化點，E 與 F 的列與主表相同。C-link 的 prior 格是無條件的，沒有 TSTR／TRTS。

| 設定 | 旋鈕 | TSTR | TRTS | FD | density | coverage | mem_rate |
|---|---|---|---|---|---|---|---|
| baseline (n=3) | w = 1 | 0.9842 ± 0.0008 | 0.9867 ± 0.0008 | 3.63 ± 0.26 | 0.932 ± 0.007 | 0.945 ± 0.002 | 0.0050 ± 0.0007 |
| A: ddim50 (n=3) | w = 1 | 0.9851 ± 0.0008 | 0.9835 ± 0.0011 | 2.81 ± 0.08 | 0.903 ± 0.009 | 0.940 ± 0.006 | 0.0046 ± 0.0005 |
| B: euler50 (n=3) | w = 1 | 0.9845 ± 0.0014 | 0.9883 ± 0.0013 | 2.83 ± 0.06 | 0.923 ± 0.007 | 0.944 ± 0.001 | 0.0044 ± 0.0003 |
| C: latent (n=3) | w = 1 | 0.9805 ± 0.0010 | 0.9786 ± 0.0011 | 6.24 ± 0.54 | 1.070 ± 0.006 | 0.949 ± 0.002 | 0.0066 ± 0.0011 |
| D: DiT (n=3) | w = 1 | 0.9817 ± 0.0014 | 0.9784 ± 0.0005 | 3.26 ± 0.17 | 0.872 ± 0.007 | 0.931 ± 0.005 | 0.0045 ± 0.0014 |
| E: VAE (n=3) | τ = 1 | 0.9466 ± 0.0157 | 0.9850 ± 0.0034 | 28.65 ± 2.69 | 1.127 ± 0.017 | 0.889 ± 0.007 | 0.0139 ± 0.0025 |
| F: GAN (n=3) | ψ = ∞ | 0.9788 ± 0.0010 | 0.9938 ± 0.0003 | 4.98 ± 0.32 | 0.841 ± 0.007 | 0.897 ± 0.002 | 0.0020 ± 0.0005 |
| F0: GAN 2014 (n=3) | ψ = ∞ | 0.6646 ± 0.0387 | 1.0000 ± 0.0000 | 244.74 ± 27.42 | 1.773 ± 0.063 | 0.011 ± 0.001 | 0.0000 ± 0.0000 |
| C-link: prior (n=3) | τ = 1 | — | — | 1060.15 ± 1.50 | 0.191 ± 0.003 | 0.020 ± 0.001 | 0.0000 ± 0.0000 |
| C-link: gauss (n=3) | τ = 1 | 0.9569 ± 0.0005 | 0.9518 ± 0.0022 | 151.42 ± 1.97 | 0.913 ± 0.008 | 0.593 ± 0.003 | 0.0001 ± 0.0001 |
| C-link: gmm (n=3) | τ = 1 | 0.9499 ± 0.0032 | 0.9300 ± 0.0005 | 231.93 ± 0.62 | 0.912 ± 0.001 | 0.444 ± 0.006 | 0.0001 ± 0.0001 |

讀法：由 w = 1 到主表的 w = 2，5 個擴散設定的 TRTS 由 0.9784–0.9883 升到 0.9995–1.0000、coverage 由 0.931–0.949 降到 0.808–0.921（種子平均的範圍）——銳利化讓類別更忠實、但更不多樣（Dhariwal & Nichol 2021 §4；Stein et al. 2023）。

## 參考列

- 真實天花板（同一套 TSTR 配方跑在真實訓練子集上，索引 0/1/2）：**0.9897 ± 0.0007**
- judge 在真實測試集上：**0.9948**
- real-vs-real（10000 對真實測試集）：FD **2.40**、density 0.933、coverage 0.945 —— 這是與格位同規模的有限樣本地板
- metric sanity：測試集兩半的 FD 2.70、雜訊對真實 12196.4、τ_mem 1.2848、null rate 0.0092
- 動態二值化的真實測試集對灰階真實測試集（E 家族在 judge 空間的域偏移地板）：FD **78.44**、density 0.327、coverage 0.468、judge 讀二值化影像 0.9733
- 二值化真實訓練影像的 TSTR 天花板（每類 1000 張，索引 0/1/2）：**0.9825 ± 0.0025**，與灰階天花板差 -0.72 pp
- 真實測試集一半對另一半（`blur_shift.json`）：原樣 precision 0.944、recall 0.942、density 0.998、coverage 0.966；高斯模糊 σ = 0.5 像素 precision 0.988、recall 0.424、density 1.449、coverage 0.728——judge 空間的 density 與 precision 隨模糊上升、recall 下降，模糊的樣本（例如 VAE）的 density 要對著這一列讀
<!-- /aggregate:main-table -->

## 圖（MNIST）

F1：guidance 掃描（六個面板對 w，誤差棒是三個訓練種子的 std）。

![F1 guidance 掃描](figures/guidance_sweep.png)

F2：步數掃描（w = 2；DDIM 在基準權重上、Euler 在 Flow Matching 權重上；第三個面板是每張影像的生成秒數）。

![F2 步數掃描](figures/steps.png)

F9：跨家族的 coverage–TSTR 平面（五個擴散設定沿 w、E 的 prior 沿 τ、E 的 gmm、F 沿 ψ、F0、
C-link 的 gauss 與 gmm；點是三個種子的平均、誤差棒是 std、點旁標旋鈕值；問的是三根旋鈕是否走在同一條曲線上）。

![F9 跨家族的 coverage 對 TSTR](figures/coverage_tstr_all_families.png)

F10：同一組序列，縱軸換成 density（`plan.md` §4.7 的 fidelity／diversity 平面），標出 real-vs-real 的操作點。

![F10 跨家族的 coverage 對 density](figures/density_coverage_all_families.png)

MNIST 全部的圖、它們的中文說明、主表、格位瀏覽器與無效格位清單、Phase 8 的三張表（等效 w、消融格位、VAE 似然）、Phase 9 的穩健性表、Phase 10 的訓練成本表、
參考數值與逐類的 PRDC 表都在一個本機頁面上：
用瀏覽器開 `figures/index.html`（只用相對路徑、不連任何外部資源、不需要 JavaScript）。
CIFAR-10 的三個執行目錄各有自己的一頁：`runs/cifar10/figures/index.html`、`runs/cifar10_b2/figures/index.html` 與 `runs/cifar10_primary/figures/index.html`。
`aggregate.py` 另外寫一份 `figures/portable.html`，把所有圖內嵌成單一檔案，可以帶到別的裝置離線看
（不進版控）。PNG 內只有數字與 ASCII 標籤，中文說明都在頁面上：matplotlib 的預設字型沒有中文字符，
燒進圖裡會在別台機器變成空框。

## 復現

一條指令、十一個階段（Phase 8 加了 `baselines` 與 `ablation`，Phase 9 加了 `robustness`，Phase 10 加了 `train_cost`）：

```
bash scripts/reproduce.sh --dry-run     # 列出各階段的指令與估時，不執行
bash scripts/reproduce.sh               # env → reference → ae → train → baselines → matrix → ablation → robustness → train_cost → figures → aggregate
bash scripts/reproduce.sh --from train  # 從某個階段接著跑到最後
```

`baselines` 在 `train` 之後訓練 E、F、F0 的三個種子並算 E 的似然；`ablation` 在 `matrix` 之後
訓練 `plan.md` §6 的變體網路、算 E-lik 變體的似然（k = 100）並跑消融矩陣；`robustness` 在 `ablation` 之後訓練
`ae_s1`、兩個穩健性 judge 與像素 PCA，在五個特徵空間裡重打分兩個矩陣的集合，最後比對協定 judge 的紀錄與 cell JSON；
`train_cost` 在 `robustness` 之後量每個有訓練的配方的訓練 FLOPs 與受控短跑（只量缺的紀錄；量測前關掉會用 GPU 的程式，
錨點沒過就不寫量測紀錄，其餘階段照常）。

續跑的語意沿用各腳本自己的：`run_matrix.py` 跳過已有 JSON 的格位（`plan.md` §2.4 第 3 條，
結果 JSON 永不覆寫），`train.py`、`train_vae.py` 與 `train_gan.py` 在最終 checkpoint 與訓練摘要
都在時跳過、只有 `_last.pt` 時以 `--resume` 續訓，E 的似然 JSON 已存在就跳過；reference、自編碼器
與 model_report 每次重跑並覆寫自己的 JSON（它們是參考值，不是格位結果）。因此，**要從零重現矩陣，
得先在一個說明理由的 commit 裡刪掉 `results/cells/`（消融則是 `results/phase8/ablation/cells/`）
與 `generated/`**——fresh clone 裡這些 JSON 是版控的，不刪的話主矩陣 153 格與消融 72 格全部會被跳過；穩健性紀錄（`results/robustness/`）與訓練成本紀錄（`results/train_cost/`）同樣永不覆寫。
單次超過 2 GPU-小時的執行（整個矩陣就是）依 `plan.md` §2.4 第 2 條要先跑 `run_matrix.py --dry-run`
再取得成本許可。

CIFAR-10 另有自己的指令：`bash scripts/reproduce.sh --dataset cifar10|cifar10_b2|cifar10_primary [--dry-run] [--from STAGE]`，
七個階段 `env → reference → ae → train → matrix → figures → aggregate`，分別在 `runs/cifar10/`、`runs/cifar10_b2/` 與
`runs/cifar10_primary/` 裡跑；`reference` 不含 `--binarise`（CIFAR-10 的 E 是高斯似然）。先導的 `train` 先訓練種子 0 的六個網路，
再依序接續前三個預算探針（Phase 12 加的 `ddpm_dit_pixel_b4` 不在 `reproduce.sh` 的清單裡，先導矩陣裡它的兩格要另外訓練才有權重）；研究的 `train` 是六個配方 × 三個種子，從零訓練到標記檔寫的預算，沒有預算探針。主資料集的 `reference`
在那個目錄重訓 judge、重算每一份參考值，judge 的門檻與自編碼器的重建閘門會擋；它的 `train` 是那個目錄的矩陣用到的配方 × 三個種子
（Phase 13 是基準，Phase 14 加 Flow Matching 與 DiT，Phase 15 加潛空間、VAE 與 GAN；潛空間的網路用 `ae` 階段訓練的自編碼器）。
Phase 16 的網格不訓練任何網路：`matrix` 階段在同一批權重上把那個目錄的 156 格跑完，C-link 用 `ae` 階段的自編碼器、沒有自己的訓練。
Phase 17 的三個組合配方各三個種子由 `train` 階段訓練（那個目錄共 27 個網路），Heun、中點法與組合的格位在 `matrix` 階段（共 246 格），
分支診斷是 `matrix` 之後多出來的 `diagnostics` 階段（`dit_guidance.py --run`：分支紀錄、對照集合，以及對照通過有效性規則的 w 上的跨骨幹交換），
所以 `--dataset cifar10_primary` 是八個階段，另外兩個 CIFAR-10 目錄仍是七個。
Phase 18 的五個網路（patch 2 的三個種子、兩個只有種子 0 的預算探針，探針接著原配方跑完的續跑點訓練）也在 `train` 階段，那個目錄共 32 個網路；
`matrix` 階段在紀錄不存在時先做三個新取樣器的實作檢核（`sampler_check.py`，不過就停在那裡），再跑格位（共 301 格）；
`diagnostics` 階段先 `dit_guidance.py --check`（引導向量的包裝退化成純模型時要重現已存的格位），再 `--run` 一次跑完兩期的單位——
既有集合的補記、類別掃描、移植（對照通過有效性規則才跑跨骨幹的）與時間窗。

版控裡有三類紀錄不是 `reproduce.sh` 產生的，重跑它既不會重建也不會覆寫它們：`cvae_cb_pixel` 三個種子的 k = 1000 似然
（它還是 E 的主設定時算的，消融只算 k = 100）；`results/phase8/ablation/superseded_lambda/` 的 λ 成像紀錄（CB 列改存
解碼器均值之前，同 id 已以均值成像重跑）；`results/phase8/archive/` 的矩陣外紀錄（舊主設定的 τ 掃描與 gauss、舊變體
`cvae_cb_pixel_bern`）。它們依「不刪除、只搬移」保留，表格只列出它們，不進任何統計。

實測時間（由 `aggregate.py` 從 `results/` 加總，標記之間不手動編輯）：

<!-- aggregate:measured-time -->
- 訓練 21 個生成網路：5.67 GPU-小時（`results/train/*.json` 的 `total_seconds` 加總，不含訓練途中的快照取樣）
- 自編碼器 `ae_s0`：0.05 GPU-小時（`results/train/ae_s0.json`）
- judge：30 秒（`results/reference/judge.json`）
- 矩陣 153 格的生成：56.99 GPU-小時（各格 `generation.generation_seconds` 加總）
- 矩陣 44 格的評估：0.10 GPU-小時（各格 end − start 減去生成秒數）；其餘 109 格的 JSON 在 CHANGELOG `-74` 修正前寫出、沒有評估時間，執行日誌的量測見 `-72`
- 以上合計：**62.81 GPU-小時**，只含上面列出的項目；消融矩陣、變體網路、似然、穩健性重打分、未計時的 reference 其餘部分與圖表另計，各 phase 的時數在 CHANGELOG 的 `audit` 條目
- 以上的秒數都是 wall-clock，含同一時段其他程式對 GPU 與 CPU 的佔用；各配方不受佔用影響的訓練 FLOPs 與受控短跑的估計在 `results/tables/train_cost.md`（Phase 10）
<!-- /aggregate:measured-time -->

在一台新機器上：

```
git clone <本倉庫> genlab && cd genlab
uv sync
uv run python scripts/env_check.py
uv run pytest                    # 含冒煙測試，只用 CPU 與合成資料，不下載 MNIST
bash scripts/reproduce.sh --dry-run
```

## 沒有做的事（`plan.md` §8）

- Phase 17 核准的三個潛空間配方（`fm_unet_latent`、`ddpm_dit_latent`、`fm_dit_latent`）以外的變因組合：像素空間的 Flow Matching + DiT、組合配方的 1000 步格位。潛空間 DiT 的第二種 patch 大小與預算探針在 Phase 18 做了 ε 目標的那一個（`ddpm_dit_latent_p2`、`ddpm_dit_latent_b8`），Flow Matching 的潛空間 DiT 沒有。對網路條件化的介入（null token、調變）也沒有做：Phase 18 只定位引導向量的差別。
- Phase 8 的四個設定（E、F、F0、C-link）以外的 VAE 與 GAN：2013 年 MLP VAE 的複刻（E0）、Stacked MNIST 的 mode 計數、birthday paradox 支撐集估計、Parzen window 似然、更大的或 ResNet 的 GAN；學習的變異數、其他雜訊排程、Phase 17 的 Heun 與中點法、Phase 18 的 `ddimmid` 與 `midflow` 以外的高階 ODE 解算器、協定裡 η > 0 的 DDIM。Phase 9 的特徵空間穩健性紀錄是作者核准的例外（`plan.md` §4.7 第 6 項）：它們在本倉庫訓練的空間裡重打分已存的集合，自成一張表，不改任何協定欄位。
- 感知或對抗式的自編碼器損失、VQ 潛碼。
- Inception FID、DINO 或 CLIP 特徵、任何預訓練網路；MNIST 與 CIFAR-10 以外的資料集或解析度（CIFAR-10 的先導、三種子研究與改為主資料集，分別是作者 2026-09-16、09-18 與 09-22 核准的）；資料增強、別的 EMA 設定、更寬的 U-Net、更強的 judge 這類會開出第二條協定線的配方改動，各自要另外核准。
- 逐模型的超參數調整；混合精度的訓練或取樣。
- 超出 `plan.md` §3.2、§4.7、§4.10、§5 所列的指標、圖、腳本或文件。
- 發布：沒有 remote、授權或 release。

## 檔案地圖

| 想看 | 檔案 |
|---|---|
| 主表（各設定 mean ± std，加未銳利化操作點表與參考列） | `results/tables/main_table.md`、`main_table.csv`、`unsharpened.csv` |
| 每格一列的完整紀錄 | `results/tables/all_cells.csv` |
| Phase 8：等效 w、消融格位（含 E-lik 摘要）、VAE 似然 | `results/tables/equivalent_w.{md,csv}`、`ablation.{md,csv}`、`vae_likelihood.md` |
| Phase 9：特徵空間的穩健性（各空間的參考列、五條主張的 τ-b 與判定句） | `results/tables/robustness.{md,csv}` |
| Phase 10：訓練成本（訓練 FLOPs、受控短跑的估計、記錄的秒數與比值、錨點） | `results/tables/train_cost.{md,csv}` |
| Phase 8 的原始紀錄：消融格位與變體的訓練摘要、VAE 的似然 | `results/phase8/ablation/cells/`、`results/phase8/ablation/train/`、`results/phase8/vae_likelihood/` |
| Phase 9 的原始紀錄：每個空間每一格的重打分、各空間的參考列 | `results/robustness/{space}/`、`results/robustness/reference/` |
| Phase 10 的原始紀錄：每個配方的 FLOPs 計數與短跑、每一批短跑的錨點 | `results/train_cost/flops/`、`results/train_cost/timing/`、`results/train_cost/batches/` |
| Phase 11：CIFAR-10 先導表（參考值與閘門、先導格位、預算探針、三條繼續條件、方向檢查、三種子研究的外推）與先導的檢視頁 | `runs/cifar10/results/tables/pilot.{md,csv}`、`runs/cifar10/figures/index.html` |
| Phase 11 的原始紀錄：先導格位、訓練摘要、參考值；決定資料集的標記檔 | `runs/cifar10/results/`、`runs/cifar10/dataset.json` |
| Phase 12：CIFAR-10 三種子研究的主表（mean ± std、MRD、未銳利化操作點、軸向 C 的資訊上限）與檢視頁 | `runs/cifar10_b2/results/tables/main_table.{md,csv}`、`runs/cifar10_b2/figures/index.html` |
| Phase 12 的原始紀錄：150 格、18 個網路的訓練摘要、兩個自編碼器的閘門比較、參考值；標記檔另記期別與預算倍數 | `runs/cifar10_b2/results/`、`runs/cifar10_b2/dataset.json` |
| Phase 13 起：CIFAR-10 主資料集的主表（基準與軸向 B、C、D 每個設定兩個取樣器，E、F 各一列；mean ± std、MRD、未銳利化操作點）與檢視頁（Phase 16 起 F1、F2、F9、F10 畫出 w、步數與旋鈕的網格，擴散曲線走這個目錄的取樣器協定） | `runs/cifar10_primary/results/tables/main_table.{md,csv}`、`runs/cifar10_primary/figures/index.html` |
| Phase 17：積分器、變因組合與 DiT 引導分支的三張表，檢視頁上的 F12 到 F14 與 V13（判讀準則在 `plan.md` §4.7 第 9 項，數字的解讀在 `CHANGELOG.md`） | `runs/cifar10_primary/results/tables/{integrator,combinations,dit_guidance}.{md,csv}`、`runs/cifar10_primary/figures/index.html` |
| Phase 17 的診斷紀錄：兩個骨幹的分支預測的內積紀錄、分支交換集合的評分（不在矩陣裡） | `runs/cifar10_primary/results/phase17/dit_guidance/` |
| Phase 18：取樣器的三個因素、潛空間 DiT 的兩個對照、引導向量的三張表，檢視頁上的 F15 到 F17 與 V14（判讀準則在 `plan.md` §4.7 第 10 項，數字的解讀在 `CHANGELOG.md`） | `runs/cifar10_primary/results/tables/{integrator_factors,latent_dit_controls,guidance_vector}.{md,csv}`、`runs/cifar10_primary/figures/index.html` |
| Phase 18 的紀錄：三個新取樣器的實作檢核；引導向量的診斷——已存集合兩兩之間的距離、移植與時間窗集合的評分與量尺、類別掃描（不在矩陣裡） | `runs/cifar10_primary/results/phase18/sampler_check.json`、`runs/cifar10_primary/results/phase18/guidance_vector/` |
| Phase 13 起的原始紀錄：格位（Phase 16 補齊後 156 格，Phase 17 之後 246 格，Phase 18 之後 301 格）、32 個網路（Phase 17 之前 18 個、Phase 18 之前 27 個）的訓練摘要、這個目錄自己訓練的 judge 與參考值、自編碼器與它發散那一次的摘要；標記檔記 `study = primary` | `runs/cifar10_primary/results/`、`runs/cifar10_primary/dataset.json` |
| 不屬於任何矩陣、依「不刪只搬」保留的舊紀錄 | `results/phase8/ablation/superseded_lambda/`、`results/phase8/archive/`、`figures/archive/` |
| 單一格位的所有原始數字 | `results/cells/{cell_id}.json` |
| 訓練摘要與損失曲線 | `results/train/*.json` |
| 天花板、judge、metric sanity、損失地板、參數配平、二值化的地板與天花板、GAN 探針的 null、模糊參考 | `results/reference/*.json` |
| 所有的圖與說明 | `figures/index.html` |
| 設計、協定常數、實驗矩陣、各 phase 的驗收條件（規範文件） | `plan.md` |
| Phase 8 的提案：查證、成本、作者的決定 | `plan-vae-gan.md` |
| 程式怎麼寫：每個模組與腳本的走讀（v1.0 的走讀，加上 Phase 8–10 一章與 Phase 11 到 17 各一章的增補） | `IMPLEMENTATION.md` |
| 每個數字怎麼來的、當時怎麼解讀 | `CHANGELOG.md` |

表格與圖一律由 `scripts/aggregate.py` 與 `scripts/figures.py` 產生，不手動編輯（`plan.md` §2.3 第 4 條）。
