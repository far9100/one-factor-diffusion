# CHANGELOG

本檔是本專案唯一的紀錄。格式與規則見 `plan.md` §2.2 第 6 條：每個任務在同一個 commit 內補一行，
區段 `## YYYY-MM-DD` 由新到舊，`NN` 為當日流水號，`action` 取 plan／add／debug／refactor／test／audit。
日期是紀錄識別碼，不是時程。

## 2026-09-07

- `2026-09-07-09` add — `training.py` 與 `scripts/train.py`，11 個測試，全套 105 個通過。**debug：** 決定性測試抓到訓練並非完全可重現（同一種子兩次跑出 0.99074 與 0.99077）——模型在 `train()` 之外建構，而播種在 `train()` 內部才發生，§4.5 要求的「初始化由訓練種子決定」因此安靜地失效。改成傳入工廠函式，由 `train()` 先播種再建構，使這件事在結構上無法寫錯。另外把 smoke 的 checkpoint 加上 `smoke_` 前綴：原本共用檔名，一次隨手的 `--smoke` 就會覆寫掉正式訓練。續跑會還原 generator 狀態，測試確認「跑一個 epoch 後續跑」與「一路跑兩個 epoch」的最終損失相同。
- `2026-09-07-08` add — `diffusion/schedule.py`、`ddpm.py`、`cfg.py`，25 個測試，全套 94 個通過。排程在 float64 下建立再降到 float32（ᾱ̄_T 會小到 1e-5 量級）；ᾱ̄_{−1} = 1 使 β̃_0 = 0，與「t > 0 才加雜訊」及 DDIM 最後一步的 ᾱ̄_prev 都一致。guidance 只有一個實作，w=1 走單次條件前向、其餘沿 batch 維串接後一次前向。**debug：** 發現 §4.3 的縮放規則在 T 小時會讓 β_end 超過 1（T=20 剛好 1.0、T=10 是 2.0），於是 α ≤ 0、ᾱ̄ 連乘變號、√ᾱ̄ 成為 NaN 且無任何錯誤訊息。已在 `for_timesteps` 夾到 0.999 並在 `NoiseSchedule` 加上 β ∈ (0,1) 的檢查；協定的 T=1000 與 smoke 的 T=50 都不受影響。
- `2026-09-07-07` add — `nn/embeddings.py`、`nn/blocks.py`、`nn/unet.py`、`scripts/model_report.py`，21 個測試。實測基準 U-Net **12,517,761 參數、2.824 GFLOPs／次前向**（§4.4 估「約 12 M」、§6 估「約 2.7 GFLOPs」皆準確）；潛空間版 12,521,220 參數但只要 0.209 GFLOPs，是像素版的 1/13.5，Phase 3 的「每張影像 FLOPs 低於基準」大幅成立。向量化注意力與逐頭迴圈的樸素實作逐元素相符；同一個 UNet 類別在 (B,1,28,28) 與 (B,4,7,7) 上都保形。DiT 的配對目標即為 12,517,761；依 18d²N + 268k 估計，d=256 時 N=10 給 12.10 M，比值 0.967，落在 ±10% 內。
- `2026-09-07-06` add — `data.py`：MNIST 載入（直接用 torchvision 的鏡像與 md5，不重寫）、[-1,1] 與 uint8 的唯一互換路徑、類別平衡子集、由種子推導 permutation 的批次迭代（不經 DataLoader）。18 個測試通過：256 個灰階值往返皆無損、⌊60000/128⌋ = 468 步、真實測試集各類為 980/1135/1032/1010/982/892/958/1028/974/1009（逐類 PRDC 的參考集因此不等量，已記錄）。
- `2026-09-07-05` add — `config.py`（§4 全部預設值與 smoke profile）、`utils.py`（種子推導、metadata 區塊、JSON 讀寫、計時、`setup_runtime`）、`matrix.py`（cell id 文法、axis 對照表、推導種子、§6 的 108 格）、`tests/conftest.py` 的合成 MNIST fixture 與 30 個單元測試，全綠，3.7 秒。`write_json` 預設拒絕覆寫以落實 §2.4 第 3 條；smoke 的 Σβ 與協定一致（都是 10.05），確保 T=50 下 √ᾱ̄_T 仍在 3e-3 量級。
- `2026-09-07-04` add — `scripts/env_check.py`；本機實跑通過（exit 0）：torch 2.11.0+cu128、CUDA 12.8、cuDNN 91900、RTX 5070、capability 12.0、`sm_120` 在 arch list 內、VRAM free 10.78 / 11.94 GiB，matmul 與 conv2d 均成功啟動核心。兩處計畫沉默處的決定（§0.4）：本腳本不寫 JSON（§4.8 列舉的參考 JSON 不含它，而 §8 禁止產出未要求的檔案），且必要架構由裝置的 capability 推導再比對 arch list，而非硬寫 `sm_120`。另外所有腳本會把 stdout 固定為 UTF-8——Windows 的 Python 3.12 預設跟隨 cp950，會讓 §2.2 要求的繁體中文輸出變亂碼。
- `2026-09-07-03` add — `CLAUDE.md`（僅指向 `plan.md` 並指明 §2 與 §2.4 具約束力）、`README.md` 骨架（目的、環境與 cu128 說明、指令、復現指標）。
- `2026-09-07-02` plan — 依作者裁決與一次獨立規格複核修訂 plan.md 共 22 處。作者三項裁決：τ_mem 改半分校準（原定義使「拿測試集自測得 1%」成為恆等式，改後 1σ = 0.14 pp 可證偽）、`gen_seed` 改為每訓練網路一批噪音（steps 與 guidance 曲線變配對比較）、axis C 三個種子共用 `ae_s0`（±std 只含擴散階段變異）。另修正五項會靜默污染結果的缺陷：取樣器不再自行 clamp（否則 axis C 的潛碼有 31.7% 座標被截斷）、smoke 的 β 端點隨 T 縮放（原本 √ᾱ̄_T = 0.78，排程索引寫錯也會通過）、smoke 補上 judge／AE epochs／EMA 0.9（原本 0.999⁴ 使取樣權重 99.6% 是初始值）、real_ceiling 種子鍵內插索引（原本 ceiling 的 std 恆為 0）、重算 cell 時一併刪除舊 generated set（原本會用舊影像配新 git_commit）。其餘為 PRDC 自身排除慣例（density 差 20%）、FD 用 eigh、TF32 新 API 等釐清。
- `2026-09-07-01` add — 建立倉庫骨架：git 初始化、`plan.md` §3.2 的目錄配置、`pyproject.toml`、`.python-version`（3.12）、`.gitignore`、`.gitattributes`（強制 LF，避免 CRLF 讓 `reproduce.sh` 在 bash 下失效）；`uv sync` 解析到 torch 2.11.0+cu128 與 torchvision 0.26.0+cu128（cu128 index 上 cp312/win_amd64 的最新版），`uv.lock` 一併入版控。
