# genlab

MNIST 上的生成模型實作：DDPM 基準，加四個單一變因軸向（DDIM 取樣器、Flow Matching
目標、潛空間擴散、DiT 骨幹），以及一套共用的評估流程。完整設計、實驗協定與階段規劃見
`plan.md`；本檔在專案完成前只是骨架。

## 目的

從基準 DDPM 出發，每個軸向只替換一個變因，用同一套評估流程量測各項技術各自的貢獻。
主要指標是 TSTR（用生成影像訓練分類器、在真實測試集上評估）。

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

## 復現

見 `plan.md` §5 Phase 7。專案完成後這裡會放主表、圖與復現步驟。
