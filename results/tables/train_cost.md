# 訓練成本（plan.md §4.7 第 5 項、§4.10，Phase 10）

記錄的訓練秒數（訓練摘要的 `total_seconds`，也是主表的訓練秒數欄）是 wall-clock：同一時段別的程式佔用 GPU 或 CPU 都算在裡面，事後扣不掉。這張表把它和兩個不受那種佔用影響的量擺在一起，記錄值本身不改。
**訓練 FLOPs**：真正的訓練函式跑 2 步與 4 步，FLOPs 差的一半是一步的計算量（前向、反向、GAN 的 n_dis 次 D 步；優化器與 EMA 不計），乘預算的步數；PFLOPs 是 10^15 FLOPs。**受控短跑**：同一個函式在新的子行程裡跑 1 個暖身 epoch 加 3 個計時 epoch，最快的計時 epoch × 預算的 epoch 數是無干擾訓練秒數的估計；一批短跑前後各量一次兩個錨點，都在容差內才寫紀錄。
FLOPs 不能換算成秒數：小網路的一步以主機送核心為主，注意力受記憶體頻寬限制，所以兩欄並列、互不換算。
括號裡的比值是那次記錄的中位數 epoch 除以最快的計時 epoch；超過 1.15 標為「整段變慢」：那次訓練從頭到尾都比安靜的機器慢，比較最長與中位數 epoch 的 1.3 倍警告看不到這種情形。

批次 `20260915T012958Z`（錨點通過，容差 ±10 %）：`cvae_bern_pixel` 參考 1.86 秒（`cvae_bern_pixel_s1.json` 的中位數 epoch），批次前 1.87 秒（+0.3%），批次後 1.82 秒（-2.4%）；`ddpm_unet_pixel` 參考 41.70 秒（`ddpm_unet_pixel_s2.json` 的中位數 epoch），批次前 41.42 秒（-0.7%），批次後 41.44 秒（-0.6%）。GPU NVIDIA GeForce RTX 5070、驅動 596.21，開始前使用率 0 %。

| 配方 | 家族 | GFLOPs／步 | 訓練 PFLOPs | 最快的計時 epoch（秒） | 計時 epoch 中位數（秒） | 估計訓練秒數 | 記錄的訓練秒數（比值） |
|---|---|---|---|---|---|---|---|
| `ddpm_unet_pixel` | diffusion | 1084 | 20.29 | 41.42 | 41.43 | 1657 | s0 1683（1.01）、s1 1733（1.06）、s2 1669（1.01） |
| `fm_unet_pixel` | diffusion | 1084 | 20.29 | 41.42 | 41.43 | 1657 | s0 1738（1.06）、s1 1715（1.03）、s2 1705（1.01） |
| `ddpm_unet_latent` | diffusion | 93.17 | 1.744 | 11.28 | 11.31 | 451 | s0 530（1.08）、s1 471（1.04）、s2 492（1.09） |
| `ddpm_dit_pixel` | diffusion | 1338 | 25.05 | 58.49 | 58.50 | 2340 | s0 2402（1.03）、s1 2345（1.00）、s2 2393（1.00） |
| `cvae_bern_pixel` | vae | 17.09 | 0.3199 | 1.87 | 1.88 | 75 | s0 75（1.00）、s1 75（1.00）、s2 75（1.00） |
| `cgan_sn_pixel` | gan | 148.7 | 2.784 | 8.94 | 8.96 | 358 | s0 380（1.01）、s1 361（1.01）、s2 362（1.01） |
| `cgan_mlp2014_pixel` | gan | 3.744 | 0.07009 | 1.59 | 1.59 | 64 | s0 66（1.04）、s1 66（1.04）、s2 66（1.04） |
| `cvae_bern_pixel_dz2` | vae | 17.08 | 0.3197 | 1.81 | 1.83 | 72 | s0 150（2.06，整段變慢） |
| `cvae_bern_pixel_dz10` | vae | 17.09 | 0.3198 | 1.82 | 1.82 | 73 | s0 141（1.95，整段變慢） |
| `cvae_bern_pixel_dz50` | vae | 17.11 | 0.3203 | 1.82 | 1.82 | 73 | s0 132（1.82，整段變慢） |
| `cvae_bern_pixel_dz200` | vae | 17.2 | 0.3219 | 1.82 | 1.83 | 73 | s0 131（1.77，整段變慢） |
| `cvae_bern_pixel_beta025` | vae | 17.09 | 0.3199 | 1.81 | 1.83 | 73 | s0 137（1.93，整段變慢） |
| `cvae_bern_pixel_beta05` | vae | 17.09 | 0.3199 | 1.82 | 1.82 | 73 | s0 165（2.28，整段變慢） |
| `cvae_bern_pixel_beta2` | vae | 17.09 | 0.3199 | 1.82 | 1.82 | 73 | s0 161（2.20，整段變慢） |
| `cvae_bern_pixel_beta4` | vae | 17.09 | 0.3199 | 1.81 | 1.81 | 72 | s0 160（2.14，整段變慢） |
| `cvae_cb_pixel` | vae | 17.09 | 0.3199 | 2.05 | 2.05 | 82 | s0 84（1.02）、s1 83（1.02）、s2 84（1.02） |
| `cvae_bern_pixel_cbdeq` | vae | 17.09 | 0.3199 | 2.07 | 2.08 | 83 | s0 84（1.01）、s1 157（1.87，整段變慢）、s2 159（1.90，整段變慢） |
| `cvae_bern_pixel_cbwarp` | vae | 17.09 | 0.3199 | 2.06 | 2.07 | 82 | s0 83（1.00）、s1 158（1.92，整段變慢）、s2 166（2.03，整段變慢） |
| `cvae_bern_pixel_cbwarp001` | vae | 17.09 | 0.3199 | 2.06 | 2.07 | 83 | s0 141（1.74，整段變慢）、s1 187（2.21，整段變慢）、s2 191（2.30，整段變慢） |
| `cvae_bern_pixel_sigma` | vae | 17.09 | 0.3199 | 1.87 | 1.87 | 75 | s0 75（1.00）、s1 129（1.67，整段變慢）、s2 142（1.97，整段變慢） |
| `cgan_sn_pixel_noema` | gan | 148.7 | 2.784 | 8.96 | 8.98 | 358 | s0 747（2.10，整段變慢）、s1 733（2.04，整段變慢）、s2 674（1.87，整段變慢） |
| `cgan_sn_pixel_nosn` | gan | 148.7 | 2.784 | 7.16 | 7.17 | 286 | s0 287（1.00） |
| `cgan_sn_pixel_nosnns` | gan | 148.7 | 2.784 | 7.15 | 7.15 | 286 | s0 287（1.00） |
| `cgan_sn_pixel_ndis1` | gan | 102.8 | 1.924 | 6.15 | 6.15 | 246 | s0 248（1.01） |
| `cgan_sn_pixel_ndis5` | gan | 286.5 | 5.364 | 17.46 | 17.48 | 698 | s0 705（1.01） |
| `cgan_sn_pixel_concat` | gan | 154.9 | 2.9 | 8.00 | 8.14 | 320 | s0 641（1.98，整段變慢） |
| `cgan_sn_pixel_orth` | gan | 270.5 | 5.063 | 20.58 | 20.59 | 823 | s0 1536（1.88，整段變慢） |
| `cgan_mlp2014_pixel_r1` | gan | 4.664 | 0.08731 | 1.92 | 1.92 | 77 | s0 129（1.68，整段變慢） |
| `cgan_mlp2014_pixel_adam` | gan | 3.744 | 0.07009 | 1.69 | 1.70 | 68 | s0 121（1.79，整段變慢） |
| `cgan_mlp2014_pixel_minimax` | gan | 3.744 | 0.07009 | 1.59 | 1.60 | 64 | s0 93（1.68，整段變慢） |

整段變慢的記錄（比值 > 1.15）：`cvae_bern_pixel_dz2` s0、`cvae_bern_pixel_dz10` s0、`cvae_bern_pixel_dz50` s0、`cvae_bern_pixel_dz200` s0、`cvae_bern_pixel_beta025` s0、`cvae_bern_pixel_beta05` s0、`cvae_bern_pixel_beta2` s0、`cvae_bern_pixel_beta4` s0、`cvae_bern_pixel_cbdeq` s1、`cvae_bern_pixel_cbdeq` s2、`cvae_bern_pixel_cbwarp` s1、`cvae_bern_pixel_cbwarp` s2、`cvae_bern_pixel_cbwarp001` s0、`cvae_bern_pixel_cbwarp001` s1、`cvae_bern_pixel_cbwarp001` s2、`cvae_bern_pixel_sigma` s1、`cvae_bern_pixel_sigma` s2、`cgan_sn_pixel_noema` s0、`cgan_sn_pixel_noema` s1、`cgan_sn_pixel_noema` s2、`cgan_sn_pixel_concat` s0、`cgan_sn_pixel_orth` s0、`cgan_mlp2014_pixel_r1` s0、`cgan_mlp2014_pixel_adam` s0、`cgan_mlp2014_pixel_minimax` s0。
