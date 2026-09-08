# genlab

MNIST 上的生成模型實作：DDPM 基準，加四個單一變因軸向（DDIM 取樣器、Flow Matching
目標、潛空間擴散、DiT 骨幹），以及一套共用的評估流程。完整設計、實驗協定與階段規劃見
`plan.md`；本檔在專案完成前只是骨架。

## 目的

從基準 DDPM 出發，每個軸向只替換一個變因，用同一套評估流程量測各項技術各自的貢獻。
主要指標是 TSTR（用生成影像訓練分類器、在真實測試集上評估）。

**讀表格前先知道一件事**：MNIST 對 TSTR 來說太容易了。實測的真實天花板是 0.9897 ± 0.0007，
而整個取樣器軸向落在距它 1.70–2.44 pp 的窄帶內；ancestral-1000 與 DDIM 的 20／50／100 步
只差 0.11–0.13 pp，不到天花板自身標準差的兩倍。所以**「四個軸向在 TSTR 上等價」是這個任務
難度的預期結果，不是實作有問題**。實測的鑑別力排序是 coverage > FD > TSTR，
保真度與多樣性那兩欄才是真正在做區分的（詳見 `plan.md` §4.7 第 1 項）。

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
