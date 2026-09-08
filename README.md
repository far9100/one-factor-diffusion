# genlab

MNIST 上的生成模型實作：DDPM 基準，加四個單一變因軸向（DDIM 取樣器、Flow Matching
目標、潛空間擴散、DiT 骨幹），以及一套共用的評估流程。完整設計、實驗協定與階段規劃見
`plan.md`；本檔在專案完成前只是骨架。

## 目的

從基準 DDPM 出發，每個軸向只替換一個變因，用同一套評估流程量測各項技術各自的貢獻。
主要指標是 TSTR（用生成影像訓練分類器、在真實測試集上評估）。

**讀表格前先知道一件事**：MNIST 上 TSTR 接近飽和（真實天花板 0.9897 ± 0.0007，
見 `results/reference/real_ceiling.json`；那個 std 來自三次抽樣、不含訓練種子變異）。
單一種子下各軸向與其比較對象的差異在 −0.4 至 +0.3 pp 之間（由 `results/cells/` 算得），
**屬暫定觀察**；各軸向是否可分辨，以 Phase 6 三個訓練種子的 std 為準。
判讀規則見 `plan.md` §4.7 第 1 項；每一次的實際數字與當時的解讀見 `CHANGELOG.md`。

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

完整的 CLI 契約見 `plan.md` §3.4。

## 看結果

一個入口就夠——用瀏覽器開本機檔案 `figures/index.html`。那頁把表格、所有圖與它們的中文說明
放在一起，只用相對路徑、不連任何外部資源。圖的 PNG 內只有數字與 ASCII 標籤，
中文都在頁面上：matplotlib 的預設字型沒有中文字符，燒進圖裡會讓它在別台機器變成空框。

其餘依用途：

| 想看 | 檔案 |
|---|---|
| 主表（各設定 mean ± std，加參考列） | `results/tables/main_table.md` |
| 每格一列的完整紀錄 | `results/tables/all_cells.csv` |
| 單一格位的所有原始數字 | `results/cells/{cell_id}.json` |
| 天花板、judge、metric sanity | `results/reference/*.json` |
| 每個數字怎麼來的 | `CHANGELOG.md` |

表格與圖一律由 `scripts/aggregate.py` 與 `scripts/figures.py` 產生，不手動編輯（`plan.md` §2.3 第 4 條）：

```
uv run python scripts/figures.py     # V 系列：從 checkpoint 與生成集合畫
uv run python scripts/aggregate.py   # 表格、F 系列與 index.html：只讀 results/
```

## 復現

見 `plan.md` §5 Phase 7。專案完成後這裡會放主表、圖與復現步驟。
