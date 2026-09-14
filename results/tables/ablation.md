# 消融格位（plan.md §6）

矩陣 72 格，已評估 72 格；每個變體只改基底的一個設定，寫在「覆寫」欄。「（基底）」列是基底模型在主矩陣裡
同一個 (取樣器, 旋鈕值, 種子) 的格位，供對照。數字是單一種子（F-ema、E-lik 與 C-cov 的每個種子各列一行），不是平均。

## E-lik：似然與資料表示法（三個種子）

每列合併似然 JSON（`vae_likelihood/`，變體用 k = 100 的檔）、訓練摘要（保險絲）與 τ = 1 的 prior 與 gmm 兩格；
每格是有紀錄的種子的 mean ± std（只有一個種子時只印平均），「種子」欄是有 prior 格位的種子數，degenerate 欄是觸發保險絲的種子數。
「abs(ℓ) 99 百分位」是測試集後驗均值重建的 logits 絕對值的 99 百分位，「每像素重建」是它的每像素對數似然；
連續似然超過 5 nats 或 200 就標 degenerate（plan.md §4.4）。CB 列的影像是解碼器均值 μ(λ)，下一節附 λ 成像的對照。

| 變體 | 似然／資料 | 種子 | ELBO | 重建 | KL | 聚合後驗 KL | abs(ℓ) 99 百分位 | 每像素重建 | degenerate | prior τ=1 TSTR | FD | coverage | gmm TSTR | FD | coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `cvae_bern_pixel`（主設定） | bernoulli／binarise | 3 | -84.31 ± 0.24 | -62.87 ± 0.19 | 21.44 ± 0.13 | 0.11 ± 0.01 | 38.5 ± 0.8 | -0.071 ± 0.000 | 否 | 0.9466 ± 0.0157 | 28.65 ± 2.69 | 0.889 ± 0.007 | 0.9578 ± 0.0074 | 13.11 ± 1.06 | 0.919 ± 0.005 |
| `cvae_cb_pixel` | cb／grey | 3 | 6154.13 ± 6.57 | 6213.99 ± 6.74 | 59.86 ± 0.49 | 2.37 ± 0.05 | 43299.4 ± 2723.6 | 7.943 ± 0.009 | 是（3／3） | 0.9125 ± 0.0185 | 435.59 ± 29.93 | 0.320 ± 0.015 | 0.9765 ± 0.0004 | 46.33 ± 4.01 | 0.874 ± 0.011 |
| `cvae_bern_pixel_cbdeq` | cb／dequantise | 3 | 3386.13 ± 2.98 | 3435.33 ± 3.05 | 49.21 ± 0.11 | 0.84 ± 0.08 | 631.3 ± 2.6 | 4.395 ± 0.003 | 是（3／3） | 0.9342 ± 0.0167 | 203.46 ± 11.34 | 0.577 ± 0.014 | 0.9730 ± 0.0053 | 25.30 ± 5.57 | 0.904 ± 0.003 |
| `cvae_bern_pixel_cbwarp` | cb／warp | 3 | 879.62 ± 0.51 | 906.06 ± 0.29 | 26.44 ± 0.22 | 0.17 ± 0.01 | 10.6 ± 0.0 | 1.166 ± 0.000 | 否 | 0.9622 ± 0.0044 | 41.91 ± 2.61 | 0.854 ± 0.009 | 0.9679 ± 0.0040 | 19.03 ± 1.54 | 0.909 ± 0.006 |
| `cvae_bern_pixel_cbwarp001` | cb／warp | 3 | 2392.56 ± 0.91 | 2435.60 ± 1.04 | 43.04 ± 0.31 | 0.48 ± 0.01 | 113.6 ± 0.2 | 3.119 ± 0.001 | 否 | 0.9490 ± 0.0064 | 102.95 ± 4.56 | 0.738 ± 0.006 | 0.9810 ± 0.0023 | 16.04 ± 0.90 | 0.923 ± 0.002 |
| `cvae_bern_pixel_sigma` | gaussian／grey | 3 | 893.25 ± 8.83 | 947.95 ± 10.21 | 54.70 ± 1.43 | 1.37 ± 0.05 | 41.8 ± 2.4 | 1.220 ± 0.013 | 否 | 0.9684 ± 0.0037 | 57.07 ± 14.21 | 0.769 ± 0.024 | 0.9806 ± 0.0010 | 12.02 ± 2.57 | 0.929 ± 0.009 |

### CB 列的成像：λ（論文慣例）→ 解碼器均值 μ(λ)

continuous Bernoulli 的均值不是 λ（Loaiza-Ganem & Cunningham 2019 Eq. 8；論文的圖展示的是 λ）。2026-09-14-26 以前
CB 三列存的是 λ，扭曲變體又對 λ 做 f_γ⁻¹，影像被夾成近乎二值；那 10 份紀錄搬到 `results/phase8/ablation/superseded_lambda/`，
矩陣裡現在是均值成像。每格是「λ → μ(λ)」，生成種子與擬合種子相同，只換成像；「→ —」表示同 id 的均值成像格位還沒有紀錄。

| 變體 | 取樣器 | 種子 | TSTR | TRTS | FD | density | coverage |
|---|---|---|---|---|---|---|---|
| `cvae_bern_pixel_cbdeq` | gmm | 0 | 0.9729 → 0.9699 | 0.9580 → 0.9629 | 18.45 → 30.50 | 0.416 → 1.046 | 0.706 → 0.901 |
| `cvae_bern_pixel_cbdeq` | prior | 0 | 0.8353 → 0.9150 | 0.7551 → 0.7727 | 114.68 → 216.54 | 0.313 → 0.688 | 0.476 → 0.567 |
| `cvae_bern_pixel_cbwarp` | gmm | 0 | 0.9801 → 0.9633 | 0.9862 → 0.9883 | 45.38 → 17.31 | 0.426 → 1.297 | 0.682 → 0.914 |
| `cvae_bern_pixel_cbwarp` | prior | 0 | 0.9726 → 0.9607 | 0.9734 → 0.9778 | 27.38 → 42.55 | 0.407 → 1.153 | 0.669 → 0.860 |
| `cvae_cb_pixel` | gmm | 0 | 0.9711 → 0.9766 | 0.9274 → 0.9450 | 28.39 → 43.23 | 0.382 → 0.955 | 0.668 → 0.880 |
| `cvae_cb_pixel` | gmm | 1 | 0.9735 → 0.9769 | 0.9288 → 0.9491 | 27.51 → 44.91 | 0.380 → 0.982 | 0.654 → 0.881 |
| `cvae_cb_pixel` | gmm | 2 | 0.9716 → 0.9761 | 0.9207 → 0.9418 | 32.37 → 50.86 | 0.377 → 0.968 | 0.653 → 0.861 |
| `cvae_cb_pixel` | prior | 0 | 0.8940 → 0.9030 | 0.4757 → 0.5157 | 352.86 → 418.78 | 0.181 → 0.419 | 0.242 → 0.322 |
| `cvae_cb_pixel` | prior | 1 | 0.9220 → 0.9338 | 0.5341 → 0.5886 | 329.21 → 417.86 | 0.216 → 0.498 | 0.271 → 0.334 |
| `cvae_cb_pixel` | prior | 2 | 0.9120 → 0.9006 | 0.4443 → 0.4956 | 407.84 → 470.15 | 0.182 → 0.428 | 0.232 → 0.304 |

## 全部消融格位

| 群組 | 模型 | 基底 | 覆寫 | 取樣器 | 旋鈕 | 值 | 種子 | valid | TSTR | TRTS | FD | density | coverage | mem_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E-dz | `cvae_bern_pixel_dz2` | `cvae_bern_pixel` | d_z=2 | prior | tau | 1.0 | 0 | True | 0.4447 | 0.9989 | 411.22 | 1.513 | 0.090 | 0.0261 |
| E-dz | `cvae_bern_pixel_dz2` | `cvae_bern_pixel` | d_z=2 | prior | tau | 0.7 | 0 | True | 0.4591 | 0.9994 | 394.45 | 1.626 | 0.083 | 0.0360 |
| E-dz | `cvae_bern_pixel_dz10` | `cvae_bern_pixel` | d_z=10 | prior | tau | 1.0 | 0 | True | 0.9090 | 0.9926 | 35.80 | 1.280 | 0.859 | 0.0196 |
| E-dz | `cvae_bern_pixel_dz10` | `cvae_bern_pixel` | d_z=10 | prior | tau | 0.7 | 0 | True | 0.9332 | 0.9999 | 35.99 | 1.679 | 0.771 | 0.0349 |
| E-dz | `cvae_bern_pixel_dz50` | `cvae_bern_pixel` | d_z=50 | prior | tau | 1.0 | 0 | True | 0.9616 | 0.9842 | 37.16 | 1.135 | 0.878 | 0.0167 |
| E-dz | `cvae_bern_pixel_dz50` | `cvae_bern_pixel` | d_z=50 | prior | tau | 0.7 | 0 | True | 0.9558 | 0.9980 | 28.46 | 1.503 | 0.819 | 0.0322 |
| E-dz | `cvae_bern_pixel_dz200` | `cvae_bern_pixel` | d_z=200 | prior | tau | 1.0 | 0 | True | 0.9648 | 0.9900 | 26.93 | 1.190 | 0.890 | 0.0155 |
| E-dz | `cvae_bern_pixel_dz200` | `cvae_bern_pixel` | d_z=200 | prior | tau | 0.7 | 0 | True | 0.9589 | 0.9995 | 31.35 | 1.575 | 0.807 | 0.0306 |
| E-dz（基底） | `cvae_bern_pixel` |  | — | prior | tau | 1.0 | 0 | True | 0.9304 | 0.9888 | 26.00 | 1.140 | 0.890 | 0.0165 |
| E-dz（基底） | `cvae_bern_pixel` |  | — | prior | tau | 0.7 | 0 | True | 0.9406 | 0.9994 | 30.02 | 1.551 | 0.822 | 0.0320 |
| E-beta | `cvae_bern_pixel_beta025` | `cvae_bern_pixel` | beta=0.25 | prior | tau | 1.0 | 0 | True | 0.9712 | 0.9193 | 78.77 | 0.739 | 0.725 | 0.0000 |
| E-beta | `cvae_bern_pixel_beta025` | `cvae_bern_pixel` | beta=0.25 | prior | tau | 0.7 | 0 | True | 0.9654 | 0.9793 | 36.57 | 1.013 | 0.772 | 0.0001 |
| E-beta | `cvae_bern_pixel_beta05` | `cvae_bern_pixel` | beta=0.5 | prior | tau | 1.0 | 0 | True | 0.9715 | 0.9664 | 39.86 | 0.874 | 0.835 | 0.0003 |
| E-beta | `cvae_bern_pixel_beta05` | `cvae_bern_pixel` | beta=0.5 | prior | tau | 0.7 | 0 | True | 0.9619 | 0.9955 | 27.95 | 1.178 | 0.810 | 0.0014 |
| E-beta | `cvae_bern_pixel_beta2` | `cvae_bern_pixel` | beta=2.0 | prior | tau | 1.0 | 0 | True | 0.8994 | 0.9917 | 53.09 | 1.346 | 0.788 | 0.0243 |
| E-beta | `cvae_bern_pixel_beta2` | `cvae_bern_pixel` | beta=2.0 | prior | tau | 0.7 | 0 | True | 0.8236 | 0.9997 | 38.35 | 1.791 | 0.745 | 0.0324 |
| E-beta | `cvae_bern_pixel_beta4` | `cvae_bern_pixel` | beta=4.0 | prior | tau | 1.0 | 0 | True | 0.6183 | 0.9969 | 165.01 | 1.506 | 0.404 | 0.0187 |
| E-beta | `cvae_bern_pixel_beta4` | `cvae_bern_pixel` | beta=4.0 | prior | tau | 0.7 | 0 | True | 0.6149 | 1.0000 | 125.38 | 1.740 | 0.358 | 0.0259 |
| E-beta（基底） | `cvae_bern_pixel` |  | — | prior | tau | 1.0 | 0 | True | 0.9304 | 0.9888 | 26.00 | 1.140 | 0.890 | 0.0165 |
| E-beta（基底） | `cvae_bern_pixel` |  | — | prior | tau | 0.7 | 0 | True | 0.9406 | 0.9994 | 30.02 | 1.551 | 0.822 | 0.0320 |
| E-lik | `cvae_cb_pixel` | `cvae_bern_pixel` | likelihood=cb, data=grey | prior | tau | 1.0 | 0 | True | 0.9030 | 0.5157 | 418.78 | 0.419 | 0.322 | 0.0000 |
| E-lik | `cvae_cb_pixel` | `cvae_bern_pixel` | likelihood=cb, data=grey | gmm | tau | 1.0 | 0 | True | 0.9766 | 0.9450 | 43.23 | 0.955 | 0.880 | 0.0146 |
| E-lik | `cvae_cb_pixel` | `cvae_bern_pixel` | likelihood=cb, data=grey | prior | tau | 1.0 | 1 | True | 0.9338 | 0.5886 | 417.86 | 0.498 | 0.334 | 0.0000 |
| E-lik | `cvae_cb_pixel` | `cvae_bern_pixel` | likelihood=cb, data=grey | gmm | tau | 1.0 | 1 | True | 0.9769 | 0.9491 | 44.91 | 0.982 | 0.881 | 0.0133 |
| E-lik | `cvae_cb_pixel` | `cvae_bern_pixel` | likelihood=cb, data=grey | prior | tau | 1.0 | 2 | True | 0.9006 | 0.4956 | 470.15 | 0.428 | 0.304 | 0.0000 |
| E-lik | `cvae_cb_pixel` | `cvae_bern_pixel` | likelihood=cb, data=grey | gmm | tau | 1.0 | 2 | True | 0.9761 | 0.9418 | 50.86 | 0.968 | 0.861 | 0.0113 |
| E-lik | `cvae_bern_pixel_cbdeq` | `cvae_bern_pixel` | likelihood=cb, data=dequantise | prior | tau | 1.0 | 0 | True | 0.9150 | 0.7727 | 216.54 | 0.688 | 0.567 | 0.0002 |
| E-lik | `cvae_bern_pixel_cbdeq` | `cvae_bern_pixel` | likelihood=cb, data=dequantise | gmm | tau | 1.0 | 0 | True | 0.9699 | 0.9629 | 30.50 | 1.046 | 0.901 | 0.0154 |
| E-lik | `cvae_bern_pixel_cbdeq` | `cvae_bern_pixel` | likelihood=cb, data=dequantise | prior | tau | 1.0 | 1 | True | 0.9446 | 0.8061 | 196.28 | 0.682 | 0.593 | 0.0006 |
| E-lik | `cvae_bern_pixel_cbdeq` | `cvae_bern_pixel` | likelihood=cb, data=dequantise | gmm | tau | 1.0 | 1 | True | 0.9700 | 0.9693 | 25.98 | 1.040 | 0.905 | 0.0142 |
| E-lik | `cvae_bern_pixel_cbdeq` | `cvae_bern_pixel` | likelihood=cb, data=dequantise | prior | tau | 1.0 | 2 | True | 0.9431 | 0.7788 | 197.58 | 0.641 | 0.571 | 0.0001 |
| E-lik | `cvae_bern_pixel_cbdeq` | `cvae_bern_pixel` | likelihood=cb, data=dequantise | gmm | tau | 1.0 | 2 | True | 0.9792 | 0.9687 | 19.42 | 1.030 | 0.906 | 0.0192 |
| E-lik | `cvae_bern_pixel_cbwarp` | `cvae_bern_pixel` | likelihood=cb, data=warp | prior | tau | 1.0 | 0 | True | 0.9607 | 0.9778 | 42.55 | 1.153 | 0.860 | 0.0162 |
| E-lik | `cvae_bern_pixel_cbwarp` | `cvae_bern_pixel` | likelihood=cb, data=warp | gmm | tau | 1.0 | 0 | True | 0.9633 | 0.9883 | 17.31 | 1.297 | 0.914 | 0.0316 |
| E-lik | `cvae_bern_pixel_cbwarp` | `cvae_bern_pixel` | likelihood=cb, data=warp | prior | tau | 1.0 | 1 | True | 0.9672 | 0.9820 | 39.03 | 1.174 | 0.859 | 0.0220 |
| E-lik | `cvae_bern_pixel_cbwarp` | `cvae_bern_pixel` | likelihood=cb, data=warp | gmm | tau | 1.0 | 1 | True | 0.9708 | 0.9916 | 20.26 | 1.327 | 0.910 | 0.0383 |
| E-lik | `cvae_bern_pixel_cbwarp` | `cvae_bern_pixel` | likelihood=cb, data=warp | prior | tau | 1.0 | 2 | True | 0.9588 | 0.9823 | 44.14 | 1.113 | 0.844 | 0.0182 |
| E-lik | `cvae_bern_pixel_cbwarp` | `cvae_bern_pixel` | likelihood=cb, data=warp | gmm | tau | 1.0 | 2 | True | 0.9695 | 0.9904 | 19.53 | 1.284 | 0.903 | 0.0343 |
| E-lik | `cvae_bern_pixel_cbwarp001` | `cvae_bern_pixel` | likelihood=cb, data=warp, warp_gamma=0.01 | prior | tau | 1.0 | 0 | True | 0.9464 | 0.9030 | 98.54 | 0.785 | 0.740 | 0.0031 |
| E-lik | `cvae_bern_pixel_cbwarp001` | `cvae_bern_pixel` | likelihood=cb, data=warp, warp_gamma=0.01 | gmm | tau | 1.0 | 0 | True | 0.9793 | 0.9744 | 15.83 | 1.060 | 0.922 | 0.0198 |
| E-lik | `cvae_bern_pixel_cbwarp001` | `cvae_bern_pixel` | likelihood=cb, data=warp, warp_gamma=0.01 | prior | tau | 1.0 | 1 | True | 0.9563 | 0.9003 | 107.64 | 0.809 | 0.731 | 0.0019 |
| E-lik | `cvae_bern_pixel_cbwarp001` | `cvae_bern_pixel` | likelihood=cb, data=warp, warp_gamma=0.01 | gmm | tau | 1.0 | 1 | True | 0.9836 | 0.9790 | 17.03 | 1.070 | 0.926 | 0.0229 |
| E-lik | `cvae_bern_pixel_cbwarp001` | `cvae_bern_pixel` | likelihood=cb, data=warp, warp_gamma=0.01 | prior | tau | 1.0 | 2 | True | 0.9442 | 0.9009 | 102.66 | 0.817 | 0.743 | 0.0015 |
| E-lik | `cvae_bern_pixel_cbwarp001` | `cvae_bern_pixel` | likelihood=cb, data=warp, warp_gamma=0.01 | gmm | tau | 1.0 | 2 | True | 0.9801 | 0.9774 | 15.27 | 1.075 | 0.921 | 0.0212 |
| E-lik | `cvae_bern_pixel_sigma` | `cvae_bern_pixel` | likelihood=gaussian, data=grey | prior | tau | 1.0 | 0 | True | 0.9703 | 0.9491 | 71.76 | 0.935 | 0.744 | 0.0003 |
| E-lik | `cvae_bern_pixel_sigma` | `cvae_bern_pixel` | likelihood=gaussian, data=grey | gmm | tau | 1.0 | 0 | True | 0.9795 | 0.9867 | 10.61 | 1.074 | 0.935 | 0.0117 |
| E-lik | `cvae_bern_pixel_sigma` | `cvae_bern_pixel` | likelihood=gaussian, data=grey | prior | tau | 1.0 | 1 | True | 0.9708 | 0.9749 | 43.40 | 1.019 | 0.792 | 0.0005 |
| E-lik | `cvae_bern_pixel_sigma` | `cvae_bern_pixel` | likelihood=gaussian, data=grey | gmm | tau | 1.0 | 1 | True | 0.9810 | 0.9900 | 10.47 | 1.104 | 0.934 | 0.0129 |
| E-lik | `cvae_bern_pixel_sigma` | `cvae_bern_pixel` | likelihood=gaussian, data=grey | prior | tau | 1.0 | 2 | True | 0.9641 | 0.9611 | 56.06 | 0.991 | 0.772 | 0.0004 |
| E-lik | `cvae_bern_pixel_sigma` | `cvae_bern_pixel` | likelihood=gaussian, data=grey | gmm | tau | 1.0 | 2 | True | 0.9814 | 0.9850 | 14.98 | 1.046 | 0.918 | 0.0068 |
| E-lik（基底） | `cvae_bern_pixel` |  | — | prior | tau | 1.0 | 0 | True | 0.9304 | 0.9888 | 26.00 | 1.140 | 0.890 | 0.0165 |
| E-lik（基底） | `cvae_bern_pixel` |  | — | gmm | tau | 1.0 | 0 | True | 0.9586 | 0.9929 | 13.66 | 1.252 | 0.921 | 0.0290 |
| E-lik（基底） | `cvae_bern_pixel` |  | — | prior | tau | 1.0 | 1 | True | 0.9476 | 0.9838 | 31.38 | 1.108 | 0.882 | 0.0136 |
| E-lik（基底） | `cvae_bern_pixel` |  | — | gmm | tau | 1.0 | 1 | True | 0.9500 | 0.9912 | 11.89 | 1.247 | 0.922 | 0.0262 |
| E-lik（基底） | `cvae_bern_pixel` |  | — | prior | tau | 1.0 | 2 | True | 0.9617 | 0.9824 | 28.57 | 1.134 | 0.895 | 0.0116 |
| E-lik（基底） | `cvae_bern_pixel` |  | — | gmm | tau | 1.0 | 2 | True | 0.9648 | 0.9908 | 13.78 | 1.266 | 0.913 | 0.0252 |
| E-gate | `cvae_bern_pixel` | `cvae_bern_pixel` | — | gauss | tau | 1.0 | 0 | True | 0.9656 | 0.9948 | 14.25 | 1.233 | 0.906 | 0.0221 |
| E-gate | `cvae_bern_pixel_gmm30` | `cvae_bern_pixel` | components=30 | gmm | tau | 1.0 | 0 | True | 0.9693 | 0.9943 | 11.85 | 1.272 | 0.930 | 0.0346 |
| E-gate（基底） | `cvae_bern_pixel` |  | — | gmm | tau | 1.0 | 0 | True | 0.9586 | 0.9929 | 13.66 | 1.252 | 0.921 | 0.0290 |
| F-ema | `cgan_sn_pixel_noema` | `cgan_sn_pixel` | ema_decay=0.0, standing_stats_batches=0 | direct | psi | inf | 0 | True | 0.9782 | 0.9958 | 5.67 | 0.821 | 0.893 | 0.0012 |
| F-ema | `cgan_sn_pixel_noema` | `cgan_sn_pixel` | ema_decay=0.0, standing_stats_batches=0 | direct | psi | 1.0 | 0 | True | 0.9592 | 0.9998 | 56.89 | 1.373 | 0.746 | 0.0083 |
| F-ema | `cgan_sn_pixel_noema` | `cgan_sn_pixel` | ema_decay=0.0, standing_stats_batches=0 | direct | psi | inf | 1 | True | 0.9793 | 0.9944 | 5.00 | 0.792 | 0.880 | 0.0016 |
| F-ema | `cgan_sn_pixel_noema` | `cgan_sn_pixel` | ema_decay=0.0, standing_stats_batches=0 | direct | psi | 1.0 | 1 | True | 0.9655 | 0.9998 | 63.98 | 1.245 | 0.735 | 0.0074 |
| F-ema | `cgan_sn_pixel_noema` | `cgan_sn_pixel` | ema_decay=0.0, standing_stats_batches=0 | direct | psi | inf | 2 | True | 0.9791 | 0.9931 | 5.38 | 0.819 | 0.886 | 0.0011 |
| F-ema | `cgan_sn_pixel_noema` | `cgan_sn_pixel` | ema_decay=0.0, standing_stats_batches=0 | direct | psi | 1.0 | 2 | True | 0.9660 | 0.9998 | 57.99 | 1.309 | 0.749 | 0.0070 |
| F-ema（基底） | `cgan_sn_pixel` |  | — | direct | psi | inf | 0 | True | 0.9778 | 0.9936 | 4.77 | 0.848 | 0.896 | 0.0025 |
| F-ema（基底） | `cgan_sn_pixel` |  | — | direct | psi | 1.0 | 0 | True | 0.9630 | 0.9998 | 63.64 | 1.356 | 0.737 | 0.0115 |
| F-ema（基底） | `cgan_sn_pixel` |  | — | direct | psi | inf | 1 | True | 0.9788 | 0.9936 | 4.81 | 0.841 | 0.900 | 0.0020 |
| F-ema（基底） | `cgan_sn_pixel` |  | — | direct | psi | 1.0 | 1 | True | 0.9588 | 0.9991 | 70.64 | 1.310 | 0.726 | 0.0137 |
| F-ema（基底） | `cgan_sn_pixel` |  | — | direct | psi | inf | 2 | True | 0.9797 | 0.9941 | 5.34 | 0.834 | 0.896 | 0.0016 |
| F-ema（基底） | `cgan_sn_pixel` |  | — | direct | psi | 1.0 | 2 | True | 0.9604 | 0.9998 | 66.92 | 1.341 | 0.728 | 0.0123 |
| F-sn | `cgan_sn_pixel_nosn` | `cgan_sn_pixel` | spectral_norm=False | direct | psi | inf | 0 | True | 0.9728 | 0.9968 | 6.63 | 0.891 | 0.890 | 0.0041 |
| F-sn | `cgan_sn_pixel_nosn` | `cgan_sn_pixel` | spectral_norm=False | direct | psi | 1.0 | 0 | True | 0.9515 | 0.9998 | 75.14 | 1.346 | 0.678 | 0.0158 |
| F-sn | `cgan_sn_pixel_nosnns` | `cgan_sn_pixel` | spectral_norm=False, loss=ns | direct | psi | inf | 0 | True | 0.9659 | 0.9976 | 7.31 | 0.896 | 0.879 | 0.0040 |
| F-sn | `cgan_sn_pixel_nosnns` | `cgan_sn_pixel` | spectral_norm=False, loss=ns | direct | psi | 1.0 | 0 | True | 0.9473 | 0.9998 | 71.99 | 1.367 | 0.688 | 0.0169 |
| F-sn（基底） | `cgan_sn_pixel` |  | — | direct | psi | inf | 0 | True | 0.9778 | 0.9936 | 4.77 | 0.848 | 0.896 | 0.0025 |
| F-sn（基底） | `cgan_sn_pixel` |  | — | direct | psi | 1.0 | 0 | True | 0.9630 | 0.9998 | 63.64 | 1.356 | 0.737 | 0.0115 |
| F-ndis | `cgan_sn_pixel_ndis1` | `cgan_sn_pixel` | n_dis=1 | direct | psi | inf | 0 | True | 0.9784 | 0.9950 | 5.89 | 0.829 | 0.886 | 0.0011 |
| F-ndis | `cgan_sn_pixel_ndis1` | `cgan_sn_pixel` | n_dis=1 | direct | psi | 1.0 | 0 | True | 0.9578 | 0.9997 | 64.62 | 1.318 | 0.728 | 0.0081 |
| F-ndis | `cgan_sn_pixel_ndis5` | `cgan_sn_pixel` | n_dis=5 | direct | psi | inf | 0 | True | 0.9786 | 0.9933 | 4.92 | 0.833 | 0.892 | 0.0008 |
| F-ndis | `cgan_sn_pixel_ndis5` | `cgan_sn_pixel` | n_dis=5 | direct | psi | 1.0 | 0 | True | 0.9649 | 0.9997 | 56.64 | 1.352 | 0.755 | 0.0088 |
| F-ndis（基底） | `cgan_sn_pixel` |  | — | direct | psi | inf | 0 | True | 0.9778 | 0.9936 | 4.77 | 0.848 | 0.896 | 0.0025 |
| F-ndis（基底） | `cgan_sn_pixel` |  | — | direct | psi | 1.0 | 0 | True | 0.9630 | 0.9998 | 63.64 | 1.356 | 0.737 | 0.0115 |
| F-cond | `cgan_sn_pixel_concat` | `cgan_sn_pixel` | conditioning=concat | direct | psi | inf | 0 | True | 0.9764 | 0.9921 | 5.27 | 0.812 | 0.887 | 0.0031 |
| F-cond | `cgan_sn_pixel_concat` | `cgan_sn_pixel` | conditioning=concat | direct | psi | 1.0 | 0 | True | 0.9555 | 1.0000 | 110.86 | 1.224 | 0.631 | 0.0165 |
| F-cond（基底） | `cgan_sn_pixel` |  | — | direct | psi | inf | 0 | True | 0.9778 | 0.9936 | 4.77 | 0.848 | 0.896 | 0.0025 |
| F-cond（基底） | `cgan_sn_pixel` |  | — | direct | psi | 1.0 | 0 | True | 0.9630 | 0.9998 | 63.64 | 1.356 | 0.737 | 0.0115 |
| F-orth | `cgan_sn_pixel_orth` | `cgan_sn_pixel` | orthogonal_beta=0.0001 | direct | psi | inf | 0 | True | 0.9772 | 0.9947 | 6.11 | 0.811 | 0.886 | 0.0032 |
| F-orth | `cgan_sn_pixel_orth` | `cgan_sn_pixel` | orthogonal_beta=0.0001 | direct | psi | 1.0 | 0 | True | 0.9597 | 1.0000 | 77.64 | 1.493 | 0.676 | 0.0105 |
| F-orth（基底） | `cgan_sn_pixel` |  | — | direct | psi | inf | 0 | True | 0.9778 | 0.9936 | 4.77 | 0.848 | 0.896 | 0.0025 |
| F-orth（基底） | `cgan_sn_pixel` |  | — | direct | psi | 1.0 | 0 | True | 0.9630 | 0.9998 | 63.64 | 1.356 | 0.737 | 0.0115 |
| F-r1 | `cgan_mlp2014_pixel_r1` | `cgan_mlp2014_pixel` | r1_gamma=10.0 | direct | psi | inf | 0 | True | 0.1190 | 0.3000 | 1519.39 | 0.298 | 0.002 | 0.0000 |
| F-r1 | `cgan_mlp2014_pixel_adam` | `cgan_mlp2014_pixel` | optimizer=adam, lr=0.0002, betas=(0.5, 0.999), lr_decay=1.0, lr_min=0.0 | direct | psi | inf | 0 | True | 0.0804 | 0.1000 | 2384.19 | 0.020 | 0.000 | 0.0000 |
| F-r1 | `cgan_mlp2014_pixel_minimax` | `cgan_mlp2014_pixel` | loss=minimax | direct | psi | inf | 0 | True | 0.1009 | 0.1000 | 1779.28 | 0.180 | 0.001 | 0.0000 |
| F-r1（基底） | `cgan_mlp2014_pixel` |  | — | direct | psi | inf | 0 | True | 0.6700 | 1.0000 | 276.32 | 1.705 | 0.011 | 0.0000 |
| C-cov | `ae_prior_latent_k1` | `ae_prior_latent` | components=1 | gmm | tau | 1.0 | 0 | True | 0.8612 | 0.7543 | 560.30 | 0.539 | 0.138 | 0.0000 |
| C-cov | `ae_prior_latent_k1` | `ae_prior_latent` | components=1 | gmm | tau | 1.0 | 1 | True | 0.8680 | 0.7489 | 563.97 | 0.548 | 0.143 | 0.0000 |
| C-cov | `ae_prior_latent_k1` | `ae_prior_latent` | components=1 | gmm | tau | 1.0 | 2 | True | 0.8649 | 0.7447 | 558.95 | 0.533 | 0.141 | 0.0000 |
| C-cov（基底） | `ae_prior_latent` |  | — | gmm | tau | 1.0 | 0 | True | 0.9534 | 0.9306 | 232.59 | 0.913 | 0.440 | 0.0001 |
| C-cov（基底） | `ae_prior_latent` |  | — | gmm | tau | 1.0 | 1 | True | 0.9472 | 0.9296 | 231.83 | 0.911 | 0.440 | 0.0001 |
| C-cov（基底） | `ae_prior_latent` |  | — | gmm | tau | 1.0 | 2 | True | 0.9490 | 0.9299 | 231.36 | 0.913 | 0.450 | 0.0002 |

## 矩陣之外的紀錄

這些 JSON 不屬於 §6 的矩陣，Phase 9 任務 1 把它們搬到 `results/phase8/archive/cells/`（原因欄標「歸檔」）：2026-09-14
從主矩陣搬來的舊主設定 `cvae_cb_pixel` 在 E-lik 格位以外的其餘格位（τ 掃描與 gauss）與舊變體名的格位。
依「不刪除、只搬移」保留；不進任何表與圖的統計。CB 的這些紀錄都是 λ 成像（2026-09-14-26 以前），
與矩陣裡均值成像的 CB 列不可直接比較；與 E-lik 格位同 id 的 λ 成像紀錄在 `superseded_lambda/`，見上面的成像對照。

| cell_id | 原因 | valid | TSTR | TRTS | FD | density | coverage | mem_rate |
|---|---|---|---|---|---|---|---|---|
| `cvae_cb_pixel-gauss1-tau1.0-s0` | 歸檔：不在消融矩陣內（λ 成像） | True | 0.9796 | 0.9432 | 26.30 | 0.366 | 0.626 | 0.0003 |
| `cvae_cb_pixel-prior1-tau0.5-s0` | 歸檔：不在消融矩陣內（λ 成像） | True | 0.8172 | 0.6287 | 390.99 | 0.262 | 0.243 | 0.0000 |
| `cvae_cb_pixel-prior1-tau0.5-s1` | 歸檔：不在消融矩陣內（λ 成像） | True | 0.7967 | 0.7268 | 368.55 | 0.283 | 0.213 | 0.0000 |
| `cvae_cb_pixel-prior1-tau0.5-s2` | 歸檔：不在消融矩陣內（λ 成像） | True | 0.7667 | 0.5375 | 551.10 | 0.215 | 0.188 | 0.0000 |
| `cvae_cb_pixel-prior1-tau0.7-s0` | 歸檔：不在消融矩陣內（λ 成像） | True | 0.8760 | 0.5731 | 356.48 | 0.228 | 0.282 | 0.0000 |
| `cvae_cb_pixel-prior1-tau0.7-s1` | 歸檔：不在消融矩陣內（λ 成像） | True | 0.8883 | 0.6550 | 326.56 | 0.266 | 0.279 | 0.0000 |
| `cvae_cb_pixel-prior1-tau0.7-s2` | 歸檔：不在消融矩陣內（λ 成像） | True | 0.8426 | 0.5173 | 464.47 | 0.218 | 0.243 | 0.0000 |
| `cvae_cb_pixel-prior1-tau0.85-s0` | 歸檔：不在消融矩陣內（λ 成像） | True | 0.8669 | 0.5238 | 348.12 | 0.206 | 0.277 | 0.0000 |
| `cvae_cb_pixel-prior1-tau0.85-s1` | 歸檔：不在消融矩陣內（λ 成像） | True | 0.9114 | 0.5960 | 321.65 | 0.240 | 0.290 | 0.0000 |
| `cvae_cb_pixel-prior1-tau0.85-s2` | 歸檔：不在消融矩陣內（λ 成像） | True | 0.8947 | 0.4817 | 425.25 | 0.204 | 0.248 | 0.0000 |
| `cvae_cb_pixel-prior1-tau1.2-s0` | 歸檔：不在消融矩陣內（λ 成像） | True | 0.9100 | 0.4106 | 374.10 | 0.151 | 0.195 | 0.0000 |
| `cvae_cb_pixel-prior1-tau1.2-s1` | 歸檔：不在消融矩陣內（λ 成像） | True | 0.9278 | 0.4609 | 349.94 | 0.179 | 0.233 | 0.0000 |
| `cvae_cb_pixel-prior1-tau1.2-s2` | 歸檔：不在消融矩陣內（λ 成像） | True | 0.9172 | 0.3954 | 410.54 | 0.153 | 0.194 | 0.0000 |
| `cvae_cb_pixel_bern-prior1-tau0.7-s0` | 歸檔：舊模型名 | True | 0.9591 | 0.9991 | 30.70 | 1.505 | 0.818 | 0.0282 |
| `cvae_cb_pixel_bern-prior1-tau1.0-s0` | 歸檔：舊模型名 | True | 0.9563 | 0.9870 | 25.43 | 1.137 | 0.901 | 0.0117 |
