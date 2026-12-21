# 特徵空間指標：Fréchet 距離與 PRDC（plan.md §4.7 第 3 項）。
"""在 judge 的 256 維特徵空間裡量「分布有多像」。

兩個指標回答的問題不同，缺一不可：

**FD** 把兩個分布都當成高斯，比較它們的均值與共變異。它是一個純量，對「整體有多接近」
很敏感，但說不出差在哪裡——保真度差和多樣性差可以給出一樣的 FD。

**PRDC** 拆開來看。precision／density 問「生成的樣本落在真實資料的支撐集裡嗎」（保真度），
recall／coverage 問「真實資料的每個區域都有生成樣本嗎」（多樣性）。模式崩潰會讓
precision 上升而 coverage 下降，這個特徵在 FD 上看不出來。

§4.7 的告誡照抄一次：這是由本專案自己訓練的分類器導出的特徵空間，而且綁在訓練它的資料集上
（根目錄是 MNIST 的 judge，CIFAR-10 的執行目錄各用自己那裡的 judge），
數字只在本專案、同一個 judge 之內可比，**不能**與論文上的 Inception-FID 或 DINO 數字相提並論。
"""

from __future__ import annotations

import torch
from torch import Tensor


def feature_stats(features: Tensor, ridge: float = 1e-6) -> tuple[Tensor, Tensor]:
    """回傳 (μ, Σ)，全程 float64。

    為什麼是 float64：ᾱ 那種連乘不在這裡，但共變異矩陣是 256×256、由上萬個樣本累加
    而來，而 FD 的最後一步要對它開平方根。float32 下最小的那些特徵值會落到與捨入誤差
    同一個量級，開根號之後放大成肉眼可見的偏差。

    為什麼用無偏估計（除以 n−1）：與 FID 原始定義一致。n 上萬時差別微不足道，
    但 smoke 模式只有 100 個樣本，那時 n 與 n−1 的差別是 1%。

    ridge 加在**這裡**而不是 `frechet_distance` 裡（§4.7 第 3 項）：這樣
    `frechet_distance` 對它收到的統計量就是精確的，測試才能拿封閉解逐位元比對，
    而不必連帶把 ridge 的效應算進去。
    """
    if features.ndim != 2:
        raise ValueError(f"特徵必須是 (N, D)，收到 {tuple(features.shape)}")
    if features.shape[0] < 2:
        raise ValueError(f"至少要兩個樣本才估得出共變異，收到 {features.shape[0]}")

    x = features.detach().to(torch.float64)
    mu = x.mean(dim=0)
    centered = x - mu
    sigma = centered.T @ centered / (x.shape[0] - 1)
    sigma = sigma + ridge * torch.eye(sigma.shape[0], dtype=sigma.dtype, device=sigma.device)
    return mu, sigma


def _psd_sqrt(matrix: Tensor) -> Tensor:
    """對稱半正定矩陣的平方根，走特徵分解（§2.1 禁用 scipy）。

    特徵值先夾到 0：理論上共變異矩陣半正定，但有限樣本加上浮點誤差會讓最小的幾個
    特徵值變成 -1e-13 這種數，開根號直接得到 NaN。smoke 模式尤其會踩到——
    100 個樣本在 256 維裡最多只張得出 99 維，其餘 157 個特徵值本來就該是 0。
    """
    eigenvalues, eigenvectors = torch.linalg.eigh(matrix)
    eigenvalues = eigenvalues.clamp_min(0.0)
    return (eigenvectors * eigenvalues.sqrt()) @ eigenvectors.T


def frechet_distance(mu1: Tensor, sigma1: Tensor, mu2: Tensor, sigma2: Tensor) -> float:
    """兩個高斯之間的 Fréchet 距離。

        FD = ‖μ1 − μ2‖² + tr(Σ1) + tr(Σ2) − 2·tr((Σ1^{1/2} Σ2 Σ1^{1/2})^{1/2})

    第一個參數是**參考分布**（真實資料），夾心由它的平方根構成（§4.7 第 3 項）。

    為什麼要繞這個對稱夾心：定義裡的項是 tr((Σ1 Σ2)^{1/2})，但 Σ1 Σ2 一般**不對稱**，
    直接對它做特徵分解會得到複數特徵值。Σ1^{1/2} Σ2 Σ1^{1/2} 與 Σ1 Σ2 相似（特徵值相同）
    但保證對稱半正定，於是 `eigvalsh` 可用、結果保證實數。

    夾心的特徵值**再夾一次 0**：`_psd_sqrt` 已經夾過一次，但夾心本身仍可能因為浮點誤差
    出現極小的負值，而下一步就是開根號。
    """
    mu1 = mu1.to(torch.float64)
    mu2 = mu2.to(torch.float64)
    sigma1 = sigma1.to(torch.float64)
    sigma2 = sigma2.to(torch.float64)

    mean_term = float(((mu1 - mu2) ** 2).sum())

    sqrt1 = _psd_sqrt(sigma1)
    sandwich = sqrt1 @ sigma2 @ sqrt1
    # eigvalsh 只讀下三角，等於默認對稱；夾心在數學上就是對稱的。
    cross = float(torch.linalg.eigvalsh(sandwich).clamp_min(0.0).sqrt().sum())

    return mean_term + float(sigma1.trace()) + float(sigma2.trace()) - 2.0 * cross


def _pairwise(a: Tensor, b: Tensor) -> Tensor:
    """成對距離，走**精確**路徑而不是 matmul 展開。

    `torch.cdist` 預設用 ‖a‖² + ‖b‖² − 2a·b 來換取速度。那個形式對 PRDC 有兩個問題：

    1. **不對稱。** 同一對點在兩次呼叫裡會差到 7e-15。PRDC 正好會踩到——半徑取自
       real-vs-real 的矩陣、球內判定取自 gen-vs-real 的矩陣，而兩個集合相同時，
       同一個距離就會出現在兩個不同的矩陣裡。差一個 ulp 就讓「第 k 近的鄰居」落在
       自己的球外，density 於是從 2.000 變成 1.9875——看起來只像是雜訊。
    2. **相消。** 兩個相近的點，‖a‖² 與 ‖b‖² 幾乎相等，相減會丟掉有效位數。
       而最近鄰距離正是「兩個相近的點」這個情形。

    實測代價（1000×1135×256，float64）：CPU 0.072 秒、CUDA 0.013 秒——
    GPU 上精確路徑反而比 matmul 路徑快。逐類十次也只有不到一秒，不值得為此冒險。
    """
    return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")


def knn_radius(features: Tensor, k: int) -> Tensor:
    """每個點到它第 k 個最近**其他**點的距離（NND_k）。

    排除自己是 §4.7 第 3 項寫死的慣例，而且它不是細節：把自己算進去的話，
    兩個相同集合的 density 會是 1.0 而不是 (k+1)/k = 1.2——保真度那一欄整整差 20%，
    而這個偏移不會跨格位抵銷，因為它取決於每格自己的樣本分布。

    做法：對自己取 k+1 個最近鄰，其中第一個是自己（距離 0），所以第 k+1 小的那個
    就是「第 k 個最近的其他點」。
    """
    if k < 1:
        raise ValueError(f"k 必須為正，收到 {k}")
    if features.shape[0] <= k:
        raise ValueError(f"樣本數 {features.shape[0]} 必須大於 k = {k}")

    x = features.to(torch.float64)
    distances = _pairwise(x, x)
    return distances.topk(k + 1, dim=1, largest=False).values[:, -1]


def prdc(generated: Tensor, real: Tensor, k: int = 5) -> dict[str, float]:
    """一對集合的 precision、recall、density、coverage。

    四個量都以「落在某個點的 NND_k 球內」定義，成員判定用 `≤`（§4.7 第 3 項）：

    - precision：生成樣本落進**任一**真實樣本球內的比例 —— 保真度
    - recall    ：真實樣本落進**任一**生成樣本球內的比例 —— 多樣性
    - density   ：每個生成樣本平均落進幾個真實球，除以 k —— 對離群點比 precision 穩健，
                  因為一個孤立的真實樣本不會把一大片區域判成「真」
    - coverage  ：**真實**樣本的球裡至少有一個生成樣本的比例 —— 對生成端的離群點穩健

    density 與 coverage 是表格裡採用的兩個數（§4.7），precision／recall 一併記下來供對照。
    """
    gen = generated.to(torch.float64)
    ref = real.to(torch.float64)

    radius_real = knn_radius(ref, k)          # (N_r,)
    radius_gen = knn_radius(gen, k)           # (N_g,)
    distances = _pairwise(gen, ref)           # (N_g, N_r)

    in_real_ball = distances <= radius_real.unsqueeze(0)   # (N_g, N_r)
    in_gen_ball = distances <= radius_gen.unsqueeze(1)     # (N_g, N_r)

    precision = float(in_real_ball.any(dim=1).double().mean())
    recall = float(in_gen_ball.any(dim=0).double().mean())
    density = float(in_real_ball.double().sum(dim=1).mean()) / k
    coverage = float(in_real_ball.any(dim=0).double().mean())
    return {"precision": precision, "recall": recall, "density": density, "coverage": coverage}


def prdc_per_class(
    generated: Tensor,
    generated_labels: Tensor,
    real: Tensor,
    real_labels: Tensor,
    k: int = 5,
    num_classes: int = 10,
) -> dict:
    """逐類算 PRDC，四個頂層純量是十類的**未加權**平均（§4.7 第 3 項）。

    逐類的參考集大小可能不等（MNIST 的真實測試集每類 892 到 1135 張，對上固定 1000 張生成；CIFAR-10 每類都是 1000 張），
    所以逐類的半徑不完全可比；類別平均可比，而且每一格都用同一個慣例。
    未加權而非依樣本數加權，是為了讓十個類別的權重相同——加權的話畫得差的類別
    只要樣本少就會被淡化。
    """
    per_class: dict[str, list[float]] = {n: [] for n in ("precision", "recall", "density", "coverage")}
    for c in range(num_classes):
        gen_c = generated[generated_labels == c]
        if gen_c.shape[0] <= k:
            # 這一類的生成樣本不到 k + 1 張，連自己的第 k 近鄰半徑都定義不了。
            # 條件生成每類固定 1000 張，走不到這裡；只有無條件格位以 judge 的預測當類別時
            # （§4.7 第 3 項）可能整類缺席。沒有樣本就沒有任何真實球被蓋到、也沒有樣本落進
            # 真實球：四個值都記 0，而不是讓整格失敗。
            for name in per_class:
                per_class[name].append(0.0)
            continue
        values = prdc(gen_c, real[real_labels == c], k)
        for name, value in values.items():
            per_class[name].append(value)

    out: dict = {name: sum(values) / len(values) for name, values in per_class.items()}
    out["k"] = k
    out["per_class"] = per_class
    return out


__all__ = ["feature_stats", "frechet_distance", "knn_radius", "prdc", "prdc_per_class"]
