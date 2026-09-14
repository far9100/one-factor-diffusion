# Phase 8 的歷史基準（VAE 與 GAN）共用的取樣器、事後密度、損失與估計量（plan.md §4.4、§4.6）。
"""設定 E（VAE）、F 與 F0（GAN）、C-link（自編碼器換先驗）在 `nn/` 之外需要的東西都在這裡：

- `samplers.py`：一次前向的取樣器 `direct`／`prior`／`gauss`／`gmm`，與截斷常態的反 CDF。
- `density.py`：逐類的全共變異高斯與對角 GMM（自寫的 EM），供 `gauss`／`gmm` 取樣器。
- `vae.py`：Bernoulli／continuous-Bernoulli／高斯的對數密度、資料表示法、ELBO、IWAE、保險絲。
- `gan.py`：hinge／非飽和／minimax 損失、R1、正交正則。
"""
