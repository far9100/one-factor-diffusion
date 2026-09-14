# genlab Phase 8：歷史基準 VAE 與 GAN 的實作計畫（2026-09-13，v0.1 草案）

> 2026-09-13 查證後的修訂：§0 與 §1 Q1／Q5 的四處數字依 `results/` 改正（祖先取樣與 DDIM-50 的生成秒數、「擴散」的 FD 範圍、coverage 的判準），C-link 的模型名由 `ae_s0` 改為 `ae_prior_latent`（checkpoint 仍是 `ae_s0.pt`），IWAE 的成本估計上修。實際的檔案切分、commit 順序、閘門門檻與 protocol constant 以 `plan.md` §5 Phase 8 與 §4.9 為準；本檔是提案紀錄，不是規範。
>
> 2026-09-14 閘門 G-E(iii) 之後的修訂：E 的主似然改為 Bernoulli 配動態二值化（模型名 `cvae_bern_pixel`），continuous Bernoulli 降為 E-lik 的消融變體（沿用 `cvae_cb_pixel` 之名，紀錄搬到 `results/phase8/ablation/`）；理由、算式與搬移的檔案見 CHANGELOG `2026-09-14-12`。本文其餘關於 CB 的敘述保留提案原貌。
>
> 2026-09-14 Phase 9 的補註：本檔是 Phase 8 的提案紀錄，規範一律以 `plan.md` 為準。成本估計、43 格的消融矩陣（Phase 8 結束時 48 格，Phase 9 後 72 格）、閘門門檻與 E 以 continuous Bernoulli 為主的敘述，都已被 `plan.md` §5 Phase 8、§4.9 與 §6 取代；附錄 B 的「（填入實測）」欄沒有回填，實測數字在 CHANGELOG `2026-09-14-23` 到 `-28`。文中引用的 `next-directions-2026-09-13.md` 與代碼 R7、R11 不在本倉庫；「state 檔」是倉庫外的現況筆記 `project-state-2026-09-13.md`。

本檔是 `plan.md` 的 Phase 8 提案（「歷史基準」），格式比照 `plan.md` 與 `project-state-2026-09-13.md`（下稱 state 檔）：
每個設定有定義、比較對象、協定常數、stop gate、成本與決定性結果；論文主張全部經 PDF 逐條查證（附錄 A），
本專案的數字全部引自 state 檔。作者決定過的三件事：**一份合併檔**；**GAN 以穩定配方為主、2014 原版為輔**；
**VAE／GAN 用各自的典型尺度、只記錄參數與 FLOPs、不配平到 U-Net**。

第一期計畫書（二）把 VAE 與 GAN 列為「背景與基準」閱讀項而未實作；本 Phase 把它們補進同一套評估協定，讓
「VAE → GAN → 擴散」的發展脈絡在同一張表上有數字。

---

## 0. 一頁摘要

**做什麼。** 兩個主設定加三個診斷設定，全部類別條件（TSTR 每類 1,000 張的協定需要標籤）：

| 設定 | 模型名 | 內容 | 銳利化旋鈕（對應 CFG 的 w） | 主矩陣格位 |
|---|---|---|---|---:|
| E：VAE | `cvae_cb_pixel` | 卷積條件 VAE（Kingma & Welling 2014 + Kingma et al. 2014 的 M2 式標籤條件），continuous-Bernoulli 解碼器，d_z = 20 | 先驗溫度 τ：z ~ N(0, τ²I)；另一個取樣器 `gmm`（Ghosh et al. 2020 的事後密度估計） | 18 |
| F：GAN | `cgan_sn_pixel` | DCGAN 尺度的卷積 G／D + spectral norm + hinge + 投影式判別器 + 條件 BN + G 的 EMA（Miyato et al. 2018；Miyato & Koyama 2018；Shmelkov et al. 2018 在 MNIST 用的是同一系的 ResNet 配方） | 截斷 ψ：z 取截斷常態、|z_i| ≤ ψ（Brock et al. 2019） | 15 |
| F0（診斷） | `cgan_mlp2014_pixel` | Goodfellow et al. 2014 ＋ Mirza & Osindero 2014 的 MLP 條件 GAN，原版損失與 SGD | 無（ψ = ∞） | 3 |
| C-link（診斷） | `ae_prior_latent`（讀 `ae_s0.pt`）+ `prior`／`gauss`／`gmm` | 軸向 C 的同一個自編碼器，先驗換成 N(0, I)（無條件）／每類高斯／每類 GMM，與 DDPM 先驗（軸向 C）對照 | — | 3 |
| E0（診斷，選配） | `vae_mlp2013` | Kingma & Welling 的 MLP 原版（500 隱藏單元、Bernoulli、Adagrad），只複刻 Fig. 2 的 ELBO–N_z 曲線，不進矩陣 | — | 0 |

**問什麼。** （1）教科書的說法在同一套協定下成不成立：VAE 模糊（precision／density 低）、GAN 銳利但較不多樣（coverage 低）、擴散兩者兼得；
（2）τ、ψ 與 w 是不是同一根旋鈕——三個家族的 coverage–TSTR 曲線是否重合（state 檔 §4.1 的等效 w 方法延伸到跨家族）；
（3）MNIST 上 GAN 的 TSTR 是否也貼天花板（Shmelkov et al. 2018：SNGAN GAN-train 99.0 %、GAN-test 99.2 %、真實 99.3 %）；
（4）「先驗」是不是 VAE 生成品質的瓶頸——同一個解碼器換 N(0, I)／GMM／DDPM 三種先驗（Dai & Wipf 2019、Ghosh et al. 2020 對 Rombach et al. 2022）；
（5）效率：1 NFE 對祖先取樣 2000 NFE；（6）穩定性：2014 原版對穩定配方的三種子離散（Lucic et al. 2018、Mescheder et al. 2018）。

**成本。** 訓練與取樣都以分鐘計，主線（8.0–8.4）約 2.0 到 2.6 GPU-小時、含消融約 4.5 到 5.1 GPU-小時（查證後上修：IWAE-1000 含類別邊際化每模型 10 到 20 分），沒有任何一次執行接近 2 小時的成本閘門；
開支大約各半在消融的訓練與逐格評估（每格 40 s），VAE 的 IWAE-1000（含類別邊際化）是主線裡最貴的一項。

**三週、三人**：第 1 週共用基礎（旋鈕文法、`direct` 取樣器、模型登錄表、新層的 FLOPs）＋ 兩個模型各自的模組與測試；第 2 週三種子訓練、
stop gate、消融；第 3 週矩陣、聚合、圖、CHANGELOG、README。

---

## 1. 研究問題與文獻預測

| # | 問題 | 文獻與其數字 | 對本專案的預測 | 決定性判準 |
|---|---|---|---|---|
| Q1 | 三個家族在「未銳利化」點（w = 1、τ = 1、ψ = ∞）的品質–多樣性 | Lucic et al. 2018 Table 2（MNIST、Inception FID、50 種子）：NS-GAN 6.8 ± 0.5、WGAN 6.7 ± 0.4、MM-GAN 9.8 ± 0.9、**VAE 23.8 ± 0.6**。Dai & Wipf 2019 Table 1（MNIST FID；GAN 列直接引自 Lucic）：VAE（cross-entropy）16.6 ± 0.4、VAE（固定 γ）52.0 ± 0.6、2-Stage VAE 12.6 ± 1.5。Dhariwal & Nichol 2021、Stein et al. 2023：擴散的 recall／多樣性高於 GAN | judge 空間的 FD 次序 擴散 < GAN < VAE（五個擴散設定在 w = 1 的 FD 為 2.81 到 6.24，基準 3.63 ± 0.26）；GAN 的 density／precision ≥ 擴散、coverage 低於基準在 w = 1 的 0.945 ± 0.002 達 3 σ 以上（real-vs-real 的 coverage 也是 0.945，五個擴散設定在 w = 1 為 0.931 到 0.949）；VAE 的 precision 最低 | 次序在三種子 3 σ 內成立；或 GAN 的 coverage 不低於擴散（與 Dhariwal & Nichol 相反，值得追） |
| Q2 | τ、ψ、w 是同一根旋鈕嗎 | Kynkäänniemi et al. 2019 Fig. 5b：截斷 ψ → 0 時 precision ↑ recall → 0；Brock et al. 2019 §3.1：截斷「以整體變化換單張品質」，IS 單調上升、FID 先好後壞；Ravuri & Vinyals 2019 Table 2：CAS 隨 ψ 從 0.2 的 5.11 % 升到 1.5 的 42.65 %；NVAE（Vahdat & Kautz 2020 §4.2）：降先驗溫度「常改善品質但減少多樣性」 | 三個家族各自的 coverage–TSTR 曲線形狀相同；等效 w 可定義 | 三條曲線在 coverage ∈ [0.75, 0.95] 的區間重合（TSTR 差 < 0.5 pp）→ 同一根旋鈕；GAN 的曲線在同 coverage 下 TSTR 系統性較低 → 家族差異不只是銳利化 |
| Q3 | MNIST 上 GAN 的 TSTR 是否也貼天花板 | Shmelkov et al. 2018 §5.2：SNGAN GAN-train 99.0 %、GAN-test 99.2 %、真實 99.3 %；Radford et al. 2015 Table 3：條件 DCGAN 的 MNIST 樣本做最近鄰分類，錯誤率 2.98 %（@50K）對真實 3.1 % | F 的 TSTR(ψ = ∞) ≈ 0.985（天花板 0.9897），TRTS ≥ 0.99 | TSTR 在天花板 0.5 pp 內 → 「TSTR 在 MNIST 對家族也不敏感」，強化 state 檔 D9；< 0.975 → 我們的 GAN 不如 Shmelkov 的 |
| Q4 | 先驗是不是 VAE 的瓶頸 | Dai & Wipf 2019 §6：聚合後驗 ≠ N(0, I)，「從 N(0, I) 取樣經解碼器可能不像資料」；Ghosh et al. 2020 Table 1：VAE 先驗 19.21 → 事後 GMM 17.66（小幅）；Tomczak & Welling 2018：標準常態先驗「過度正則化」；Rombach et al. 2022：LDM 就是「第二階段用擴散模型當先驗」 | 同一個 `ae_s0`（β_kl = 1e-4）：N(0, I) 先驗極差、GMM 中等、DDPM 先驗最好（state 檔 §4.2 的 FD 6.24／12）；β = 1 的 CVAE 三者差距縮小 | 「先驗」一個變因就解釋 VAE 與軸向 C 的差距 → 兩階段論證有實測；GMM 就追平 DDPM 先驗 → 軸向 C 的 13.5 倍便宜還能再省 |
| Q5 | 效率 | 1 NFE；DCGAN 尺度 G 約 0.1 GFLOPs／張 | 生成 10k 張 < 1 s（祖先取樣三種子平均 4,829 s、DDIM-50 三種子平均 244 s；主表顯示的種子 0 值是 4,884 與 253） | 只是記錄；主表的效率欄多兩列 |
| Q6 | 原版 GAN 為何不穩、穩定配方修了什麼 | Goodfellow et al. 2014 §6「Helvetica scenario」（G 把太多 z 塌到同一個 x）；Mescheder et al. 2018：未正則化的 GAN 在 Dirac-GAN 上不收斂，R1 使之收斂；Lucic et al. 2018：「沒有證據顯示任何演算法穩定贏過 NS-GAN」、超參數與種子比演算法重要；Yazıcı et al. 2019 Table 2：G 的 EMA 把 CIFAR-10 NS-GAN 的 FID 16.84 ± 1.00 → 12.56 ± 0.17 | F0 三種子的 FD 離散 ≫ F；F 去掉 EMA 後 FD 變差且離散變大；去掉 SN 後可能發散 | F0 的 coverage 種子 std > 5 × F 的 std、或有種子塌到 ≤ 5 類 → 教科書說法實測；F0 也穩 → MNIST 太簡單，寫進限制 |
| Q7 | 記憶化 | Carlini et al. 2023 §6：擴散模型在 CIFAR-10「洩漏的訓練資料是 GAN 的兩倍以上」（每 100 萬張樣本抽出 DDPM 232–301 張對 StyleGAN-ADA 150 張）；Gu et al. 2025：50k 張時 0 % | N = 60k 下三家族 mem_rate 都 ≤ null（state 檔 §4.7）；差異要到 state 檔 R7 的 N 掃描才看得到 | 只記錄；R7 加 GAN 是後續 |

補一句與指標有關的文獻：Theis et al. 2016（摘要；§3.2 證明似然對樣本觀感、§3.5 論 Parzen）指出對數似然、Parzen 估計與樣本觀感「在高維下基本上彼此獨立」，Table 1 的 k-means 模型
Parzen 313 nats 贏過真實分布的 243；Goodfellow 2014 自己的 Parzen 225 ± 2、Mirza 2014 的 132 ± 1.8。所以本 Phase **不用 Parzen 當指標**
（附錄 C 只重算一次對照歷史），VAE 的 ELBO／IWAE 只當家族內的參考欄，不進跨家族比較。

---

## 2. 設定定義

### 2.1 E：`cvae_cb_pixel`（類別條件卷積 VAE）

**複刻對象。** Kingma & Welling 2014（AEVB：ELBO、重參數化、高斯後驗的解析 KL，App. B：−D_KL = ½ Σ_j (1 + log σ_j² − μ_j² − σ_j²)）；
標籤條件依 Kingma, Rezende, Mohamed & Welling 2014 的 M2：p(y) = Cat(π)、p(z) = N(0, I)、p_θ(x | y, z)，編碼器 q_φ(z | x, y)。
解碼器似然用 Loaiza-Ganem & Cunningham 2019 的 continuous Bernoulli（CB）：對 [0, 1] 灰階像素，Bernoulli 似然「不是一個一致的機率模型，
因為忽略了正規化常數」；CB 補上 C(λ) = 2·tanh⁻¹(1 − 2λ)/(1 − 2λ)（λ ≠ 0.5，否則 2），在 MNIST 上 ELBO 改善約 300 nats 且樣本「明顯較銳利」。
這讓 E 與其他設定用**同一份灰階訓練資料**（不二值化），又避開「Bernoulli 用在灰階」這個文獻點名的錯誤。

**架構（典型尺度，約 3.5 M 參數，不配平）。**

| 部件 | 結構 |
|---|---|
| 編碼器 | 輸入 1 + 10 通道（影像 ⊕ one-hot 標籤展成常數通道）→ conv 4×4 s2 (32) → conv 4×4 s2 (64) → conv 3×3 (128) → flatten → FC 256 → (μ, log σ²) ∈ R^{20} × 2；GroupNorm(8)、SiLU（沿用 `nn/blocks.py` 的慣例） |
| 解碼器 | [z ⊕ Embedding(10 → 10)(y)] → FC 256 → FC 128·7·7 → convT 4×4 s2 (64) → convT 4×4 s2 (32) → conv 3×3 (1) → logits λ = sigmoid(·) |
| 輸出 | 生成影像 = 解碼器均值 λ（不從 CB 抽樣），映射到 uint8 |

**訓練配方（協定常數，見 §3）。** 目標 −ELBO = −E_q[log CB(x | λ)] + β·KL，β = 1，L = 1；Adam 1e-3、batch 128、40 epoch（18,720 步）、
不用 EMA（VAE 慣例；`training.py` 的 EMA 設 0）。與原論文的差異要在 CHANGELOG 明列：Adagrad {0.01, 0.02, 0.1} → Adam 1e-3；
MLP 500 隱藏單元 → 卷積；M = 100 → 128；Bernoulli → CB；無條件 → M2 式條件。

**取樣器。** `prior`：z ~ N(0, τ²I)，τ 是旋鈕；`gmm`：對每個類別 y 用訓練集的 μ_φ(x, y)（後驗均值）擬合 10 分量 GMM
（Ghosh et al. 2020 §4 用 10 分量 GMM，潛碼 16 維見其 App. C；對角共變異是本專案的選擇，Ghosh 未指明），自寫 torch EM，不加相依套件；
`gmm` 無旋鈕（τ 固定 1.0 只為文法一致）。

**家族內參考欄（不跨家族比較）。** 測試集 ELBO 與 IWAE 邊際似然 log p(x) = log Σ_y (1/10) p(x | y)，IWAE k = 1,000
（NVAE 用 1,000；Burda et al. 2016 用 5,000）；同時對**動態二值化**測試集報一個 Bernoulli 變體的數字（§2.5 的 E-lik 消融），
才能與文獻對照：Burda 2016 Table 1 單層 VAE 86.76 nats、VampPrior 論文的標準先驗 VAE 84.50、NVAE 78.01。

### 2.2 F：`cgan_sn_pixel`（類別條件 SN-GAN，DCGAN 尺度）

**複刻對象。** 架構準則依 Radford et al. 2015 §3（D 用步幅卷積、G 用分數步幅卷積；BN 在 G 與 D、但 G 的輸出層與 D 的輸入層除外；
去掉 FC 隱藏層；G 用 ReLU＋Tanh 輸出；D 用 LeakyReLU），權重 N(0, 0.02)、影像縮放到 [−1, 1]、batch 128、Adam 2e-4（Radford：β₁ = 0.5；
0.9 造成「震盪與不穩定」）。判別器加 spectral normalization（Miyato et al. 2018 Eq. 8：W̄ = W/σ(W)，一輪 power iteration 即足）、
hinge 損失（Miyato et al. 2018 Eq. 16–17；Miyato & Koyama 2018 Eq. 11 的 max(0, 1 − D(x, y)) 與 max(0, 1 + D(G(z, y), y)) 形式）、
投影式條件（Miyato & Koyama 2018 Eq. 3／7：f(x, y) = yᵀVφ(x) + ψ(φ(x))；ImageNet-128 上 concat 的 intra-FID 141.2 對投影 103.1，
AC-GAN「以失去多樣性為代價」），G 用 conditional BN（Miyato & Koyama §5.1；Shmelkov 2018 App. A 的 MNIST SNGAN 也是 CBN + 投影 + hinge + SN，
但他們用 CIFAR-10 的 ResNet 配方：n_dis = 5、100k 步、batch 64；本專案是 DCGAN 尺度，Q3 的對照要記得這個差異）。
G 的權重 EMA 依 Yazıcı et al. 2019（Table 4：β = 0.999 時 CIFAR-10 FID 13.77、無平均 18.14）與 Brock et al. 2019（0.9999）；
本專案沿用協定的 0.999（步數只有 18,720，0.9999 的視窗太長）。

**架構（典型尺度：G 約 2.2 M、D 約 0.4 M 參數）。**

| 部件 | 結構 |
|---|---|
| G | z ∈ R^{128} ~ N(0, I)（Miyato 2018 的 128 維）→ FC 256·7·7 → CBN(y) → ReLU → convT 4×4 s2 (128) → CBN(y) → ReLU → convT 4×4 s2 (64) → CBN(y) → ReLU → conv 3×3 (1) → tanh |
| D | conv 4×4 s2 (64) → LeakyReLU 0.1 → conv 4×4 s2 (128) → LeakyReLU 0.1 → conv 3×3 (256) → LeakyReLU 0.1 → 全域平均 φ ∈ R^{256} → ψ(φ) = Linear(256 → 1) ＋ 投影 Embedding(10 → 256)(y)·φ；所有權重 SN；無 BN（LeakyReLU 斜率 0.1 取 Miyato 2018；Radford 用 0.2） |

**訓練配方。** hinge；Adam α = 2e-4、β = (0.0, 0.9)、n_dis = 2（Miyato & Koyama §5 用 α = 2e-4、β₁ = 0、β₂ = 0.9、5 次 D 更新；
Brock 用 2 次；MNIST 上 2 次夠，n_dis 進消融）；預算以 G 的更新數計：18,720 步（與擴散的參數更新數相同），D 每步更新 2 次，
每次各 128 張真實＋128 張生成；batch 128；G-EMA 0.999；每 100 步記 D／G 損失、每 epoch 記 FD（用 judge，2,000 張）當收斂曲線。

**取樣器。** `direct`：一次前向。旋鈕 ψ：截斷常態，|z_i| ≤ ψ，ψ = ∞ 即不截斷（Brock 2019 §3.1：閾值 2、1、0.5、0.04；「降低閾值直接提高 IS
（類似 precision），FID 先小幅改善、變化消失後急劇變差」）。**實作要求：**用共用的均勻亂數經截斷常態的反 CDF 生成 z，讓同一組 `gen_seed`
在不同 ψ 下逐張配對（state 檔 §9.2 的配對慣例）；重抽樣法會破壞配對。Brock 指出「部分較大的模型不適合截斷、會出現飽和瑕疵」，
用 orthogonal regularization（β = 1e-4）把可截斷的模型比例從 16 % 提到 60 %——本專案的 G 有 BN，是否出現瑕疵由 `clip_fraction` 與
Sat 值判讀，orthogonal regularization 進消融。

### 2.3 F0：`cgan_mlp2014_pixel`（2014 原版，診斷）

依 Goodfellow et al. 2014 §5（G：ReLU ＋ sigmoid 的 MLP；D：maxout ＋ dropout；k = 1；動量 SGD）與 Mirza & Osindero 2014 §4.1 的 MNIST 條件版：
z ∈ R^{100} 均勻於單位超立方體；G：z → 200 ReLU、y → 1000 ReLU、合併 1200 ReLU → 784 sigmoid；D：x → maxout 240 單元 × 5 片、
y → maxout 50 × 5、合併 maxout 240 × 4 → sigmoid；SGD、minibatch 100、初始學習率 0.1 以 1.00004 的因子指數衰減到 1e-6、動量 0.5 → 0.7、
dropout 0.5。損失用 Goodfellow §3 建議的非飽和版（最大化 log D(G(z))，「早期梯度強得多」；Mirza §3.1 寫的是原始 minimax 式，
minimax 版放進 F-r1 那組消融）。無 SN、無 EMA、無 BN。三種子、ψ = ∞、只跑 18,720 步 G 更新（Mirza 以驗證似然早停，本專案不早停）。**沒有 stop gate**：塌陷或發散本身就是結果（Goodfellow §6 的 Helvetica scenario）。
Mirza 自己的 Parzen 132 ± 1.8 輸給無條件的 225 ± 2，論文自稱「proof-of-concept」——預期它明顯不如 F。

### 2.4 C-link：`ae_prior_latent`（`ae_s0.pt`）換先驗（診斷）

軸向 C 的自編碼器（4×7×7、β_kl = 1e-4、無條件）配三種先驗，共三格：（a）`prior`：N(0, I) 直接取樣——無條件，只能報 FD／PRDC，不能報 TSTR，
格位標「無條件」；（b）`gauss`：每類一個全共變異高斯（196 維，每類約 6,000 個後驗均值足以估計）；`gmm`：每類 10 分量對角 GMM，
都擬合在該類訓練影像的後驗均值上 → 條件取樣，全部指標可報；（c）DDPM 先驗 = 現有軸向 C 格位（w = 1 的 FD 6.24 ± 0.54、w = 2 的 11.99 ± 0.20，三種子）。
三者只差「先驗」一個變因，解碼器相同。（a）（b）零訓練，只要 EM 與三格評估。

### 2.5 消融（種子 0，`results/phase8/ablation/`，不進主矩陣）

| 編號 | 設定 | 模型數 | 變因 | 複刻的主張 |
|---|---|---:|---|---|
| E-dz | E，d_z ∈ {2, 10, 50, 200}（主設定 20） | 4 | 潛碼維度 | Kingma & Welling Fig. 2：N_z ∈ {3, 5, 10, 20, 200} 的 ELBO 曲線；Theis 2016：似然與樣本品質可獨立——看 ELBO 隨 d_z 改善時 TSTR／FD 是否跟著 |
| E-beta | E，β ∈ {0.25, 0.5, 2, 4} | 4 | KL 權重 | Higgins et al. 2017：β > 1 換來解耦、犧牲重建；Rybkin et al. 2021 §3.1：β-VAE 等價於固定 σ² = β/2 的 σ-VAE |
| E-lik | E，解碼器 ∈ {Bernoulli（動態二值化訓練與評估；**在 8.1 就先訓，供 G-E 的 NLL 檢查**）, 高斯 + 全域可學 σ（Rybkin 2021 Eq. 8：σ*² = MSE）} | 2 | 似然 | Loaiza-Ganem 2019（CB 對 Bernoulli）；Rybkin 2021 Table 2（未校準的單位變異高斯 FID 遠差於 σ-VAE）；Bernoulli 變體給文獻可比的 NLL |
| E-gate | E，`gmm` 分量數 ∈ {1（每類單一全共變異高斯）, 30}（10 分量已在主矩陣） | 0（只評估） | 事後密度 | Ghosh et al. 2020 §4 |
| F-ema | F，無 G-EMA（**三種子**，因為主張是離散） | 3 | 平均 | Yazıcı 2019 Table 2／4 |
| F-sn | F，無 SN（保留 hinge）；F，無 SN 且 NS 損失 | 2 | 正則化 | Miyato 2018 Table 2（標準 CNN：標準損失 FID 29.3 對 hinge 25.5，CIFAR-10）；Mescheder 2018 |
| F-ndis | F，n_dis ∈ {1, 5} | 2 | D／G 更新比 | Miyato 2018 Table 1 的設定 C（n_dis = 1）對 ResNet 設定（5） |
| F-cond | F，一個變體：G 的條件改為 z ⊕ Embedding(y)（Mirza 式）且 D 的條件改為 concat | 1 | 條件注入 | Miyato & Koyama 2018 App. A Table 3（CIFAR-10 FID：concat 19.2 對投影 17.5） |
| F-orth | F，G 加 orthogonal regularization β = 1e-4 | 1 | 截斷相容性 | Brock 2019 §3.1 |
| F-r1 | F0 ＋ R1（γ = 10）；F0 ＋ Adam(2e-4, 0.5)；F0 用 Mirza 的 minimax 損失 | 3 | 收斂 | Mescheder 2018 Eq. 9（CIFAR-10 用 γ = 10）；Radford 2015；Goodfellow §3 |

消融模型共 E 系 10、F 系 12（F0 系的 3 個約 3 分鐘一個）；評估在旋鈕的「未銳利化」點加一個銳利化點（τ ∈ {1.0, 0.7}、ψ ∈ {∞, 1.0}），
F0 系只有 ψ = ∞：E 系 20 格 + E-gate 2 格 + F 系 9 × 2 + 3 = 21 格，合計 43 格。

---

## 3. 協定常數（新增到 plan.md §4.9）

| 常數 | 值 | 來源／理由 |
|---|---|---|
| E 的 d_z | 20 | Kingma & Welling 的 MNIST N_z = 20 |
| E 的 β、L、優化器 | 1、1、Adam 1e-3，batch 128，40 epoch（18,720 步），EMA 0 | ELBO 原味；Adam 是唯一的現代替換 |
| E 的似然 | continuous Bernoulli；λ 用 sigmoid | Loaiza-Ganem 2019 |
| E 的旋鈕 τ_grid | {0.5, 0.7, 0.85, 1.0, 1.2}，τ_main = 1.0 | NVAE Fig. 4：MNIST 用 t = 1.0，其他資料集 0.5–0.7；1.2 看反方向 |
| E 的 `gmm` | 每類 10 分量對角 GMM，EM 100 步，擬合於訓練集後驗均值 | Ghosh 2020 |
| E 的 IWAE k | 1,000（開發時 100） | NVAE；Burda 用 5,000 |
| F 的 z、損失、優化器 | z ∈ R^{128} ~ N(0, I)；hinge；Adam 2e-4、β = (0.0, 0.9)；n_dis = 2；batch 128；G-EMA 0.999；18,720 步 G 更新 | Miyato 2018／Miyato & Koyama 2018／Brock 2019；EMA 與步數沿用協定 |
| F 的旋鈕 ψ_grid | {0.5, 1.0, 1.5, 2.0, ∞}，ψ_main = ∞ | Brock 2019 的 2、1、0.5；ψ = 2 時每維只有 4.6 % 被截 |
| F0 | 完全依 Mirza 2014 §4.1（見 §2.3），18,720 步 | 原版 |
| 生成集合 | 每類 1,000 張、uint8、sidecar 記旋鈕 | 同 §4.x |
| 種子 | 訓練種子 {0, 1, 2}；`gen_seed = sha("gen|{model}|s{seed}")` 在旋鈕值間配對 | 同 state 檔 §9.2 |
| 影像值域 | E：[0, 1]（sigmoid）；F／F0：[−1, 1]（tanh）→ 由 `generate.to_uint8` 統一 | — |

---

## 4. 評估整合

### 4.1 cell id 文法（§4.8 的擴充）

現行：`{model}-{sampler}{steps}-w{w:.1f}-s{seed}`。擴充為 `{model}-{sampler}{steps}-{knob}{value}-s{seed}`，knob ∈ {w, tau, psi}，
value 一位小數或 `inf`；既有 108 格的 id 不變（knob = w）。例：`cvae_cb_pixel-prior1-tau1.0-s0`、`cvae_cb_pixel-gmm1-tau1.0-s0`、
`cgan_sn_pixel-direct1-psiinf-s1`、`cgan_mlp2014_pixel-direct1-psiinf-s2`、`ae_prior_latent-prior1-tau1.0-s0`（無條件，標記）、`ae_prior_latent-gauss1-tau1.0-s0`、
`ae_prior_latent-gmm1-tau1.0-s0`（模型名不能帶 `_s0`：checkpoint 命名會在模型名後再接 `_s{seed}`）。`matrix.Cell` 加 `knob: tuple[str, float]`（w 是其中一種），`format_w` 改成 `format_knob`，
`Cell.nfe` 對 `direct`／`prior`／`gauss`／`gmm` 為 1。
`AXIS_BY_MODEL_SAMPLER` 加 E、F 兩個家族與診斷標記（診斷構造不進主表，同 state 檔的慣例）。

### 4.2 取樣器

`generate.py` 新增 `direct`（GAN）、`prior`（VAE 與 C-link，含 τ）、`gauss`／`gmm`（VAE 與 C-link 的事後密度）；四者都吃 `(model, labels, knob, generator)` 回傳影像張量，
再走既有的 `to_uint8` 與 sidecar。`evaluate.build_sampler` 依家族分派；`time_one_batch` 量 1 NFE 的每張毫秒（預期 < 0.1 ms／張，
要把 batch 250 的固定開銷分開記）。

### 4.3 指標

TSTR／TRTS／FD／PRDC／記憶化／效率全部沿用，不改 schema；cell JSON 的 `metadata` 多 `knob` 欄，`efficiency` 的 NFE = 1、GFLOPs 由
`model_report.py` 對 ConvTranspose2d／Linear／Embedding／CBN 的解析公式算（新層要加公式與測試）。VAE 的 ELBO／IWAE 寫進
`results/phase8/vae_likelihood/{model}_s{seed}.json`，不進 cell JSON。

### 4.4 聚合與圖

`aggregate.py`：主表多 E、F 兩列（旋鈕欄標示 τ_main／ψ_main）；`family_curve` 對 knob 泛化；新增「跨家族等效 w」表：對 E、F 的每個旋鈕值，
以 coverage 相等內插到基準 DDPM 的 w（state 檔 §4.1 的方法）。`figures.py`：F 圖新增一張「coverage–TSTR 全家族」（五個擴散設定 × w、
E × τ、F × ψ、F0 一點、C-link 三點），與一張「density–coverage 全家族」。

---

## 5. 程式碼變更清單

| 檔案 | 變更 | 測試（`tests/`） |
|---|---|---|
| `src/genlab/nn/vae.py`（新） | `CVAEEncoder`、`CVAEDecoder`、`CVAE`（`encode`、`decode`、`sample(labels, tau)`、`sample_gmm`） | 形狀；重參數化的梯度存在；decode(encode(x)) 的 λ 在 (0, 1) |
| `src/genlab/baselines/vae.py`（新） | `continuous_bernoulli_log_prob`（λ ≈ 0.5 用 Taylor 展開）、`gaussian_kl`、`elbo_loss`、`iwae_log_marginal(k)`、`fit_gmm`（torch EM） | KL 解析式對 Monte Carlo；log C(λ) 在 0.5 附近連續且 CB 對 Bernoulli 的差是常數；IWAE 隨 k 單調（Burda Thm 1）於玩具模型；EM 在合成 GMM 上收斂 |
| `src/genlab/nn/gan.py`（新） | `SpectralNorm`（自寫 power iteration，1 步，緩衝 u）、`ConditionalBatchNorm2d`、`Generator`、`ProjectionDiscriminator`、`MLPGenerator2014`、`MaxoutDiscriminator2014` | SN 後 σ(W̄) ≈ 1（對隨機矩陣，多輪迭代後）；CBN 每類參數獨立；輸出形狀與值域 |
| `src/genlab/baselines/gan.py`（新） | `hinge_d_loss`、`hinge_g_loss`、`ns_loss`、`r1_penalty`、`orthogonal_reg`、`truncated_normal(u, psi)`（反 CDF）、`GANTrainer`（雙優化器、n_dis、G-EMA、每 epoch 的 judge-FD、續訓、快照） | hinge 符號與飽和；`truncated_normal`：|z| ≤ ψ、ψ = ∞ 等於標準常態、同 u 在不同 ψ 下單調；CPU 冒煙（512 張合成資料、1 epoch、損失有限） |
| `src/genlab/training.py` | VAE 走既有迴圈（`loss_fn` 介面、EMA 0）；GAN 迴圈獨立但共用 EMA／快照／續訓的輔助函式 | 既有測試不變；VAE 的續訓測試 |
| `src/genlab/config.py` | `VAEConfig`、`GANConfig`、`GAN2014Config`、`Phase8Config`（τ_grid、ψ_grid、IWAE k、GMM） | 預設值快照測試 |
| `src/genlab/matrix.py` | `Cell.knob`、`format_knob`／`parse_cell_id`、E／F／診斷家族、`nfe` | 108 格 id 不變；新格數 39；round-trip |
| `src/genlab/generate.py` | `direct`／`prior`／`gauss`／`gmm` 取樣器；sidecar 記 knob；`to_uint8` 的值域參數 | 每類 1,000 張、uint8、配對（同 seed 不同 ψ 的 u 相同） |
| `scripts/evaluate.py` | 模型登錄表（把寫死的 `DiT(profile.dit)`、`ae_s0.pt` 改成表驅動，state 檔 D2 指出的痛點）；`build_sampler` 分派 | 登錄表覆蓋所有模型名 |
| `scripts/train_vae.py`、`scripts/train_gan.py`（新） | CLI：`--train-seed`、`--variant`（消融）、`--epochs`；寫 `results/train/*.json` 同格式 | CLI 冒煙 |
| `scripts/model_report.py`、`src/genlab/eval/efficiency.py` | ConvTranspose2d／Linear／Embedding／CBN 的 FLOPs | 手算對照 |
| `scripts/aggregate.py`、`scripts/figures.py` | §4.4 | 聚合的三種子測試加 E／F |
| `scripts/reproduce.sh` | 第 8 階段：train_vae ×3 → train_gan ×3 ×2 → C-link → run_matrix → aggregate | dry run 估時 |
| `scripts/parzen.py`（選配） | 附錄 C 的歷史對照 | — |

相依不變（torch、torchvision、numpy、tqdm、matplotlib、pytest）；GMM 與 SN 都自寫。

---

## 6. 執行順序、stop gate 與成本

| 步 | 內容 | GPU 時 | stop gate |
|---|---|---:|---|
| 8.0 | 共用基礎：文法、取樣器介面、登錄表、FLOPs、測試 | 0 | 全部既有測試通過；108 格 id 與 JSON 不變（`generated_is_stale()` 的陷阱見 §8） |
| 8.1 | E 三種子訓練 + ELBO／IWAE；E-lik 的 Bernoulli 變體（種子 0）提前到這裡 | 訓練 4 × 4 分；IWAE-1000 含 10 類邊際化 = 10⁸ 次解碼器前向，約 10 到 20 分／模型 × 4 | **G-E**：（i）種子 0 的 Bernoulli 變體在動態二值化測試集的 IWAE-1000 邊際 NLL ≤ 90 nats（單層 MLP 都有 86.76；超過就是架構或優化的錯）；（ii）三種子的測試集重建 judge 準確率 ≥ 0.99（資訊有穿過瓶頸，比照 Phase 3 的閘門）；（iii）三種子 τ = 1 的樣本 TRTS ≥ 0.95、每類 coverage ≥ 0.3 |
| 8.2 | F 三種子訓練 | 3 × 8 分 | **G-F**：三種子皆完成且（i）TRTS ≥ 0.98（Shmelkov 的 GAN-test 99.2 %）；（ii）每類 coverage ≥ 0.5；（iii）最後 10 個 epoch 的 judge-FD 相對變動 ≤ 20 %（收斂）；任一種子失敗 → 先查 F-sn／F-ndis 消融再決定是否調整協定常數（調整要記 CHANGELOG） |
| 8.3 | F0 三種子、C-link | 3 × 3 分 + 1 分 | 無閘門（診斷） |
| 8.4 | 主矩陣 39 格 | 39 × 40 s ≈ 26 分 | 39 格 valid；`run_matrix.py` 可續跑 |
| 8.5 | 消融（§2.5：E 系 9 個模型（Bernoulli 變體已在 8.1）、F 系 9 個、F0 系 3 個；43 格） | ≈ 1.9 h 訓練（9 × 4 + 9 × 8 + 3 × 3 分）+ 0.5 h 評估 | — |
| 8.6 | 聚合、圖、README、CHANGELOG、`reproduce.sh` dry run | 0 | README 數字由 `aggregate.py` 產生；§9 逐項證據 |

主線（8.1–8.4）≈ 16 + 40 + 24 + 10 + 26 分 ≈ 1.9 h，含消融 ≈ 4.3 GPU-小時。成本估算的依據：G／解碼器單次前向約 0.1 GFLOPs
（DDPM U-Net 2.824），訓練步數與擴散相同；IWAE 的 10⁸ 次解碼器前向以每秒約 2 × 10⁵ 次估；若實測超過估計 3 倍，先看資料載入而非模型。

---

## 7. 決定性結果與判讀規則

- **Q1 次序**：FD（judge）在未銳利化點呈 擴散 < GAN < VAE 且各差 > 3 σ；密度／precision 呈 GAN ≥ 擴散 > VAE；coverage 呈 擴散 > GAN。
  任一反向都是可寫的結果（例如 GAN 的 coverage 不輸擴散 → Dhariwal & Nichol 的差距在 MNIST 尺度不存在）。
- **Q2 同一根旋鈕**：把 E × τ、F × ψ、五個擴散設定 × w 畫在 coverage–TSTR 平面；若三家族曲線在 coverage ∈ [0.75, 0.95] 重合（TSTR 差 < 0.5 pp），
  結論是「可用性由多樣性決定、與家族無關」；若 GAN 曲線系統性偏低，family 有獨立的效應。等效 w 表對 τ、ψ 各給一列。
- **Q3 TSTR 天花板**：F 的 TSTR(ψ = ∞) 在 0.9897 的 0.5 pp 內 → 與 Shmelkov 的 MNIST 結果一致，TSTR 對家族也不敏感；
  E 的 TSTR(τ = 1) 若 ≥ 0.97 → 模糊樣本仍可用（Theis 的「應用決定評估」），FD 與 TSTR 的脫鉤在 VAE 上最明顯。
- **Q4 先驗**：C-link 的 (a) < (b) < (c)（FD 從大到小）且 (b) 與 (c) 的差 > 3 σ → 「先驗」是軸向 C 收益的來源，Dai & Wipf／Ghosh 的
  兩階段論證有實測；(b) ≈ (c) → GMM 先驗就夠，軸向 C 的擴散先驗在 MNIST 是多餘的（重要的負結果）。
- **Q6 穩定性**：F0 的三種子 coverage std > 5 × F 的、或任一種子的類別數 ≤ 5 → 原版不穩的教科書說法成立；F-ema（三種子）的 FD 比 F 差 ≥ 1 且 std ≥ 2 倍 →
  Yazıcı 的主張成立；F-sn 發散或 coverage 崩 → SN 是穩定的關鍵。全部都穩 → 「MNIST 太簡單看不到不穩定」寫進限制，等 R11 的資料集。
- **無資訊**：三種子 std 蓋過所有家族差；或 E／F 的 TSTR 都在天花板 0.3 pp 內且 FD 都在地板 2.40 附近（不可能，VAE 的 FD 預期 > 10）。

---

## 8. 風險與已知陷阱

1. **`generated_is_stale()`**（state 檔 §6）：Phase 8 的第一個 commit 就會讓 108 組集合「過期」；`run_matrix.py` 跳過已有 JSON，但任何重打分要走
   `load_generated()`。建議 8.0 一併把判準改成取樣器模組雜湊（plan.md §2.4 第 3 條）。
2. **GAN 的種子離散**（Lucic 2018）：F 的 FD std 可能是擴散的數倍；主表要報，等效 w 用種子平均內插。
3. **截斷瑕疵**（Brock 2019）：帶 BN 的 G 在 ψ ≤ 0.5 可能飽和；用 `clip_fraction` 判讀，F-orth 消融備用。
4. **配對**：截斷用反 CDF 才能跨 ψ 配對；`gauss`／`gmm` 取樣器與 `prior` 不配對（記在 sidecar）。
5. **CB 的數值**：log C(λ) 在 λ → 0.5 有 0/0，用 Taylor 展開（Loaiza-Ganem §3 Prop. 1 的附註說他們的實作就是這樣做）；λ 用 logits 參數化避免 0／1。
6. **TSTR 的標籤對齊**：條件模型的樣本標籤是「意圖標籤」，TRTS 檢查對齊（GAN-test）；F0 若條件失效（TRTS 低），TSTR 的下降是標籤錯而非影像差，
   兩者要分開報。
7. **judge 對模糊影像**：VAE 的 FD 可能由模糊主導（judge 特徵離流形），這正是 Q1 要量的；多 judge 的穩健性欄（state 檔 D8）之後補。
8. **記憶化模組**：VAE 的解碼器均值是平滑影像，像素 L2 的最近鄰距離分布會偏大，mem_rate 對 VAE 幾乎必為 0——記錄即可，不解讀。
9. **登錄表重構**先於一切新模型，否則 `evaluate.py` 每加一個模型就多一個分支（state 檔 D2 的痛點）。
10. **值域**：E 輸出 [0, 1]、F 輸出 [−1, 1]、擴散 [−1, 1]；統一在 `to_uint8`，測試要覆蓋三種。

---

## 9. plan.md 修訂清單

| 節 | 修改 |
|---|---|
| §1.2 | 加設定 E（VAE）、F（GAN）：比較對象是「同一套評估協定下的所有設定」，明寫不配平參數；F0、C-link、E0 標為診斷 |
| §1.3／§1.4 | 範圍：歷史基準納入；Parzen 不採用；VAE 的似然只在家族內 |
| §2.1 | 相依不變（GMM、SN 自寫） |
| §4.2／§4.6 | 「銳利化旋鈕」的一般定義（w、τ、ψ）；取樣器表加 `direct`、`prior`、`gmm` |
| §4.4 | 新目標：ELBO（CB）、hinge |
| §4.8 | 模型名、cell id 文法的 knob 欄、家族表 |
| §4.9 | 第 3 節的常數 |
| §5 | Phase 8（8.0–8.6）與 G-E、G-F |
| §6 | +39 格；消融目錄 `results/phase8/` |
| §8 | 若列有「VAE／GAN 實作」則劃掉；新增「Stacked MNIST、birthday paradox、Parzen」為選配（附錄 C） |
| §9 | 完成定義加：39 格、兩個閘門的證據、`reproduce.sh` 第 8 階段 dry run |

---

## 10. 時程與分工（三週、三人；聚會兩次）

| 週 | 王法（召集人；共用基礎） | 李杰耘（VAE） | 林子翔（GAN） |
|---|---|---|---|
| 1 | 8.0：knob 文法、`direct`／`prior`／`gmm` 介面、模型登錄表、FLOPs 公式、測試；`generated_is_stale()` 改雜湊 | `nn/vae.py`、`baselines/vae.py`、測試；讀 Kingma & Welling App. B／C、Loaiza-Ganem §3 | `nn/gan.py`、`baselines/gan.py`、測試；讀 Miyato 2018 §2／App. A、Miyato & Koyama §3、Brock §3.1 |
| 2 | 8.4 矩陣、`aggregate`／`figures` 的家族泛化 | 8.1 三種子、G-E、IWAE、E-dz／E-beta／E-lik | 8.2／8.3 三種子、G-F、F-ema／F-sn／F-ndis／F-cond |
| 3 | 8.6：README、CHANGELOG、`reproduce.sh`、跨家族等效 w 表與兩張圖 | C-link、E-gate；VAE 章節的判讀 | F0、F-orth／F-r1；GAN 章節的判讀 |

聚會 A（第 1 週末）：確認 §3 的常數與兩個閘門；聚會 B（第 3 週末）：讀結果、決定是否把 E／F 併進主表的定義、決定下一步。

---

## 附錄 A. 論文與查證狀態

「V」= 主張與數字見於論文正文（附節／表）；「未印」= 場所為常見引用但 PDF 未印出。

| 論文 | arXiv／來源 | 場所 | 查證 | 用在 |
|---|---|---|---|---|
| Kingma & Welling, Auto-Encoding Variational Bayes | 1312.6114 | ICLR 2014 | V（§5：500 隱藏單元、Bernoulli、Adagrad {0.01, 0.02, 0.1}、M = 100、L = 1；Fig. 2 的 N_z；App. B 的 KL） | E、E0、E-dz |
| Kingma, Rezende, Mohamed & Welling, Semi-supervised Learning with Deep Generative Models | 1406.5298 | NeurIPS 2014 | V（Eq. 2 的 M2；50 維 z、500 softplus、動態二值化；Fig. 1b） | E 的條件方式 |
| Sohn, Yan & Lee, Learning Structured Output Representation…（CVAE） | NeurIPS 2015 | — | V（條件先驗 p(z∣x)；MNIST 象限實驗 Table 1）——本專案不採用條件先驗 | 對照 |
| Burda, Grosse & Salakhutdinov, Importance Weighted Autoencoders | 1509.00519 | ICLR 2016 | V（Thm 1 單調；Table 1：VAE 86.76、IWAE k=50 84.78；L_5000；動態二值化） | IWAE、G-E |
| Higgins et al., β-VAE | OpenReview Sy2fzU9gl | ICLR 2017 | 摘要 V；目標式經 Burgess et al. 2018（1804.03599）Eq. 5 確認 | E-beta |
| Theis, van den Oord & Bethge, A note on the evaluation of generative models | 1511.01844 | ICLR 2016 | V（摘要的三者獨立；§3.2 似然對樣本；§3.5 Parzen；Table 1：k-means 313 > 真實 243、GAN 225、擴散 220） | §1、附錄 C |
| Loaiza-Ganem & Cunningham, The continuous Bernoulli | 1907.06845 | NeurIPS 2019 | V（Eq. 7 的 C(λ)；§5.2 約 300 nats；樣本較銳利） | E 的似然 |
| Dai & Wipf, Diagnosing and Enhancing VAE Models | 1903.05789 | ICLR 2019 | V（§6 先驗不匹配；Table 1 MNIST FID：VAE 16.6／52.0、2-Stage 12.6、NS-GAN 6.8） | Q1、Q4 |
| Ghosh et al., From Variational to Deterministic Autoencoders | 1903.12436 | ICLR 2020 | V（§4 10 分量 GMM；Table 1：VAE 19.21 → 17.66） | `gmm`、Q4 |
| Rybkin, Daniilidis & Levine, Calibrated Decoders | 2006.13202 | ICML 2021 | V（Eq. 8 σ*² = MSE；β-VAE ≡ σ² = β/2；Table 2） | E-lik、E-beta |
| Vahdat & Kautz, NVAE | 2007.03898 | NeurIPS 2020 | V（Table 1 MNIST 78.01 nats；§4.2 溫度；Fig. 4 MNIST t = 1.0） | τ_grid、參考 NLL |
| Tomczak & Welling, VAE with a VampPrior | 1705.07120 | AISTATS 2018 | V（Table 1：標準先驗 VAE −84.50 → VampPrior −82.38） | Q4、參考 NLL |
| Goodfellow et al., Generative Adversarial Nets | 1406.2661 | NeurIPS 2014 | V（§3 非飽和；§5 架構；k = 1；Table 1 Parzen 225 ± 2；§6 Helvetica） | F0 |
| Mirza & Osindero, Conditional GAN | 1411.1784 | — | V（§4.1 全部超參數；Table 1：132 ± 1.8） | F0 |
| Radford, Metz & Chintala, DCGAN | 1511.06434 | ICLR 2016 | V（§3 準則；§4：Adam 2e-4、β₁ 0.5、batch 128、N(0, 0.02)；Table 3 條件 DCGAN MNIST 2.98 %） | F |
| Miyato et al., Spectral Normalization for GANs | 1802.05957 | ICLR 2018 | V（Eq. 8、App. A power iteration；Eq. 16–17 hinge；Table 1 設定 A–F；Table 2：hinge 25.5 對標準 29.3、ResNet 21.7） | F、F-sn |
| Miyato & Koyama, cGANs with Projection Discriminator | 1802.05637 | ICLR 2018 | V（Eq. 3／7；Table 1 intra-FID 141.2 對 103.1；§5：α 2e-4、β (0, 0.9)、5 次 D；§5.1 CBN；App. A Table 3） | F、F-cond |
| Mescheder, Geiger & Nowozin, Which Training Methods for GANs do actually Converge? | 1801.04406 | ICML 2018 | V（Dirac-GAN；Eq. 9 R1；CIFAR-10 γ = 10） | Q6、F-r1 |
| Brock, Donahue & Simonyan, BigGAN | 1809.11096 | ICLR 2019 | V（§3.1 截斷；16 % → 60 % 可截斷；EMA 0.9999；hinge + 投影；2 次 D） | ψ、F-orth |
| Lucic et al., Are GANs Created Equal? | 1711.10337 | NeurIPS 2018 | V（結論；Table 2 MNIST FID：NS-GAN 6.8、VAE 23.8；Inception 特徵） | Q1、Q6 |
| Shmelkov, Schmid & Alahari, How good is my GAN? | 1807.09499 | ECCV 2018（未印） | V（§5.2：99.0／99.2／99.3；App. A 的 MNIST SNGAN 配方） | Q3、G-F |
| Yazıcı et al., The Unusual Effectiveness of Averaging in GAN Training | 1806.04498 | ICLR 2019 | V（Table 2：16.84 → 12.56；Table 4：β 0.999 → 13.77） | G-EMA、F-ema |
| Metz et al., Unrolled GANs；Srivastava et al., VEEGAN | 1611.02163；1705.07761 | ICLR 2017；NeurIPS 2017 | V（Stacked MNIST 1,000 modes；兩篇的數字不可跨篇比較） | 附錄 C |
| Karras et al., StyleGAN2-ADA | 2006.06676 | NeurIPS 2020 | V（判別器過擬合；FFHQ-256 2k 張 78.80 → 16.49） | 附錄 C（R7） |
| Arora & Zhang, Do GANs actually learn the distribution?（v2） | 1706.08224 | ICLR 2018 版未取得 | V（birthday paradox 檢定；CelebA 約 400 張出現重複） | 附錄 C |
| Carlini et al., Extracting Training Data from Diffusion Models | 2301.13188 | USENIX Security 2023 | V（§6：擴散 vs GAN 兩倍） | Q7 |
| Dhariwal & Nichol 2021；Stein et al. 2023；Kynkäänniemi et al. 2019；Ravuri & Vinyals 2019；Rombach et al. 2022；Gu et al. 2025 | 見 `next-directions-2026-09-13.md` 附錄 A | — | V | Q1、Q2、Q4、Q7 |

## 附錄 B. 與第一期設定的對照（填入實測）

| 設定 | 參數 | 單次前向 GFLOPs | NFE | 訓練秒數 | 生成 10k 張（秒） |
|---|---:|---:|---:|---:|---:|
| 基準 DDPM（state 檔 §3.4） | 12,517,761 | 2.824 | 2000 | 1,695 | 4,829 |
| C：潛空間 | 12,521,220 + AE 964,617 | 0.209 + 0.145 | 2000 | 498 + 184 | 385 |
| E：`cvae_cb_pixel` | 約 3.5 M（實測填） | 約 0.1（填） | 1 | 約 240（填） | < 1（填） |
| F：`cgan_sn_pixel` | G 約 2.2 M、D 約 0.4 M（填） | 約 0.1（填） | 1 | 約 480（填） | < 1（填） |
| F0：`cgan_mlp2014_pixel` | G 約 2.4 M、D 約 1.2 M（填） | 約 0.005（填） | 1 | 約 180（填） | < 1（填） |

## 附錄 C. 選配延伸（不在 Phase 8 的閘門內）

1. **Stacked MNIST 的 1,000 modes**（Metz et al. 2017 §3.3.1：三張數字疊成 RGB、用預訓練分類器算每通道類別、報覆蓋的 mode 數與對均勻分布的 KL；
   Metz 的小型 D 模型 0 步展開 628 ± 141 → 10 步 817 ± 38；VEEGAN Table 2 的重做：DCGAN 99、VEEGAN 150、ALI 16——兩篇不可互比）。
   F 與 F0 加一個 3 通道版就能跑，coverage 的粗版對照。
2. **Birthday paradox 支撐集估計**（Arora & Zhang 2017：s 張樣本裡出現重複 → 支撐集約 s²；CelebA 上 DCGAN 約 400 張就有重複）：
   用 judge 特徵最近鄰做，在 F、F0、E 上各一次，與 coverage 對照。
3. **Parzen window**：重算 Goodfellow Table 1 的 225 ± 2 與 Mirza 的 132 ± 1.8（σ 在驗證集交叉驗證），只為歷史對照；Theis 已證其無效。
4. **E0 的 Fig. 2 複刻**：K&W 原版 MLP、N_z ∈ {3, 5, 10, 20, 200}、Adagrad，畫 ELBO 對「看過的訓練樣本數」；一小時內。
5. **R7 的 N 掃描加 GAN**（`next-directions` R7）：GAN 在小 N 下的判別器過擬合（Karras 2020）與擴散的記憶化並排；ADA 當消融。
