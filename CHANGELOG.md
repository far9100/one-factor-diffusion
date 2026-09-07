# CHANGELOG

本檔是本專案唯一的紀錄。格式與規則見 `plan.md` §2.2 第 6 條：每個任務在同一個 commit 內補一行，
區段 `## YYYY-MM-DD` 由新到舊，`NN` 為當日流水號，`action` 取 plan／add／debug／refactor／test／audit。
日期是紀錄識別碼，不是時程。

## 2026-09-07

- `2026-09-07-03` add — `CLAUDE.md`（僅指向 `plan.md` 並指明 §2 與 §2.4 具約束力）、`README.md` 骨架（目的、環境與 cu128 說明、指令、復現指標）。
- `2026-09-07-02` plan — 依作者裁決與一次獨立規格複核修訂 plan.md 共 22 處。作者三項裁決：τ_mem 改半分校準（原定義使「拿測試集自測得 1%」成為恆等式，改後 1σ = 0.14 pp 可證偽）、`gen_seed` 改為每訓練網路一批噪音（steps 與 guidance 曲線變配對比較）、axis C 三個種子共用 `ae_s0`（±std 只含擴散階段變異）。另修正五項會靜默污染結果的缺陷：取樣器不再自行 clamp（否則 axis C 的潛碼有 31.7% 座標被截斷）、smoke 的 β 端點隨 T 縮放（原本 √ᾱ̄_T = 0.78，排程索引寫錯也會通過）、smoke 補上 judge／AE epochs／EMA 0.9（原本 0.999⁴ 使取樣權重 99.6% 是初始值）、real_ceiling 種子鍵內插索引（原本 ceiling 的 std 恆為 0）、重算 cell 時一併刪除舊 generated set（原本會用舊影像配新 git_commit）。其餘為 PRDC 自身排除慣例（density 差 20%）、FD 用 eigh、TF32 新 API 等釐清。
- `2026-09-07-01` add — 建立倉庫骨架：git 初始化、`plan.md` §3.2 的目錄配置、`pyproject.toml`、`.python-version`（3.12）、`.gitignore`、`.gitattributes`（強制 LF，避免 CRLF 讓 `reproduce.sh` 在 bash 下失效）；`uv sync` 解析到 torch 2.11.0+cu128 與 torchvision 0.26.0+cu128（cu128 index 上 cp312/win_amd64 的最新版），`uv.lock` 一併入版控。
