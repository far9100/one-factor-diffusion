# 等效 w（plan.md §4.10）

對 E 的每個 τ 與 F 的每個 ψ，找基準 DDPM（`ddpm_unet_pixel`，ancestral1000）沿 w_grid 的種子平均 coverage 曲線上
取到同一個 coverage 的 w（分段線性反插，沿 w 遞增取第一個跨越的線段；超出基準範圍記 `—`）。
這是三個旋鈕之間唯一有意義的換算：不比旋鈕值，只比它們造成的 coverage。

基準曲線：w = 1: 0.945、w = 1.5: 0.922、w = 2: 0.888、w = 3: 0.832、w = 5: 0.745、w = 8: 0.655。

| 家族 | 模型 | 旋鈕 | 值 | coverage（種子平均） | n | 等效 w |
|---|---|---|---|---|---|---|
| E | `cvae_bern_pixel` | tau | 0.5 | 0.608 ± 0.014 | 3 | — |
| E | `cvae_bern_pixel` | tau | 0.7 | 0.822 ± 0.011 | 3 | 3.24 |
| E | `cvae_bern_pixel` | tau | 0.85 | 0.890 ± 0.008 | 3 | 1.97 |
| E | `cvae_bern_pixel` | tau | 1.0 | 0.889 ± 0.007 | 3 | 1.98 |
| E | `cvae_bern_pixel` | tau | 1.2 | 0.819 ± 0.009 | 3 | 3.30 |
| F | `cgan_sn_pixel` | psi | 0.5 | 0.383 ± 0.012 | 3 | — |
| F | `cgan_sn_pixel` | psi | 1.0 | 0.730 ± 0.006 | 3 | 5.48 |
| F | `cgan_sn_pixel` | psi | 1.5 | 0.864 ± 0.004 | 3 | 2.43 |
| F | `cgan_sn_pixel` | psi | 2.0 | 0.896 ± 0.003 | 3 | 1.88 |
| F | `cgan_sn_pixel` | psi | inf | 0.897 ± 0.002 | 3 | 1.86 |
