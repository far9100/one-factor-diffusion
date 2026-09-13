# 把一個生成集合評估成一份 cell JSON（plan.md §4.7、§4.8）。
"""評估流程的單一入口：一個生成集合進去，一份完整的 cell JSON 出來。

集中在這裡而不是散在 `evaluate.py` 裡，是因為 §4.8 的 schema 是一份契約——
每一格、每一個軸向都必須產出同樣的鍵。契約寫在一個地方，四個軸向接上來時
就不可能各自漏掉不同的欄位。Phase 8 的 VAE 與 GAN 也走同一個入口：
它們的格位多了 `knob`／`knob_value` 兩個鍵，其餘一字不差。

這一支**只記數字，不畫圖**（§4.7 第 4 項）：V11 的失敗圖廊與 V12 的記憶化配對圖
都由 `figures.py` 從這裡記下的索引去畫。理由是 §4.10 規則 1 的分工——
畫圖的腳本不算指標，算指標的腳本不畫圖。
"""

from __future__ import annotations

import torch
from torch import Tensor

from genlab.config import Profile
from genlab.data import Split
from genlab.eval.classifier_metrics import trts, tstr
from genlab.eval.feature_metrics import feature_stats, frechet_distance, prdc_per_class
from genlab.eval.memorization import calibrate, memorization_report
from genlab.matrix import Cell, memorization_split_seed
from genlab.nn.classifier import Classifier, embed, predict
from genlab.utils import utc_timestamp

# §4.8 的頂層鍵。測試直接比對這個常數，所以新增欄位一定要同步改計畫。
CELL_KEYS = (
    "cell_id",
    "model",
    "axis",
    "sampler",
    "steps",
    "w",
    "knob",
    "knob_value",
    "train_seed",
    "valid",
    "metadata",
    "generation",
    "tstr",
    "trts",
    "features",
    "memorization",
    "efficiency",
)


def feature_metrics(
    judge: Classifier,
    generated: Split,
    real_test: Split,
    profile: Profile,
    *,
    labels: Tensor | None = None,
    labels_source: str = "conditioning",
) -> dict:
    """judge 的 256 維特徵空間裡的 FD 與逐類 PRDC（§4.7 第 3 項）。

    FD 的參考分布是真實測試集，所以夾心用它的共變異平方根構成。逐類 PRDC 的類別
    預設是生成時要求的標籤；無條件的格位（C-link 的 `prior`）沒有要求的標籤，
    呼叫端改傳 judge 的預測並標 `labels_source = "judge"`，寫進 JSON 讓讀表的人知道
    那一格的逐類值是怎麼分的類。
    """
    cfg = profile.evaluation
    gen_features = embed(judge, generated.images)
    real_features = embed(judge, real_test.images)

    mu_real, sigma_real = feature_stats(real_features, ridge=cfg.fd_ridge)
    mu_gen, sigma_gen = feature_stats(gen_features, ridge=cfg.fd_ridge)

    gen_labels = generated.labels if labels is None else labels
    prdc = prdc_per_class(gen_features, gen_labels, real_features, real_test.labels, k=cfg.prdc_k)
    prdc["labels_source"] = labels_source
    return {"fd": frechet_distance(mu_real, sigma_real, mu_gen, sigma_gen), "prdc": prdc}


def memorization_metrics(
    cell: Cell, generated: Split, real_train: Split, real_test: Split, profile: Profile
) -> dict:
    """記憶化區塊（§4.7 第 4 項）。

    τ_mem 在這裡就地校準，而不是從 `metric_sanity.json` 讀。兩個理由：
    校準只花 0.2 秒，重算 108 次也只有 22 秒；而且這樣 `evaluate.py` 不依賴
    `reference.py --sanity` 先跑過，格位可以獨立重算。兩邊用的是同一個函式與
    同一個種子（`memorization_split_seed()`），所以數值必然一致。

    `nearest` 只有旋鈕主值且 `train_seed = 0` 的格位才記（§4.7 第 4 項）——
    擴散矩陣 11 格，Phase 8 再加 7 格，正好是 V12 要畫的那些。
    """
    cfg = profile.evaluation
    calibration = calibrate(
        real_test.images,
        real_train.images,
        percentile=cfg.mem_percentile,
        split_fraction=cfg.mem_calibration_split,
        seed=memorization_split_seed(),
        bins=cfg.mem_hist_bins,
        hist_max=cfg.mem_hist_max,
    )
    is_main = cell.is_main(cfg) and cell.train_seed == 0
    return memorization_report(
        generated.images,
        real_train.images,
        tau=calibration["tau"],
        bins=cfg.mem_hist_bins,
        hist_max=cfg.mem_hist_max,
        n_nearest=16 if is_main else 0,
    )


def build_cell_report(
    cell: Cell,
    *,
    generation: dict,
    tstr_block: dict | None,
    trts_block: dict | None,
    features: dict,
    memorization: dict,
    efficiency: dict,
    metadata: dict,
) -> dict:
    """把各區塊組成 §4.8 的 cell JSON。

    `valid` 由 `generation.nonfinite_count` 決定：發散的格位仍然保留它的 JSON 與
    它算出來的數字（那些數字本身是事實），但 `aggregate.py` 會把它排除在所有表格與
    圖之外，並在 `index.html` 單獨列出。沒有這個旗標，一個發散的格位會以一個
    「比較低的分數」混進表格裡，看起來只像是那個設定比較差。

    `tstr` 與 `trts` 允許是 None：無條件的格位沒有要求的標籤，這兩個指標無從定義，
    鍵仍然在（契約不變），值是 null，聚合把它當缺值。
    """
    # `end_timestamp` 在這裡重蓋，不沿用傳進來的：呼叫端的 `metadata_block` 是在
    # `evaluate_generated_set` 的引數裡建好的，Python 先算引數再呼叫，那個時間戳因此
    # 落在 TSTR／FD／PRDC／記憶化**之前**——Phase 6 的 108 格就這樣把每格約 40 秒的
    # 評估記成 0 秒（`-72`）。報告組裝的這一刻才是這一格真正結束的時間。
    metadata = {**metadata, "end_timestamp": utc_timestamp()}
    return {
        "cell_id": cell.cell_id,
        "model": cell.model,
        "axis": cell.axis,
        "sampler": cell.sampler,
        "steps": cell.steps,
        "w": cell.w,
        # 旋鈕名與旋鈕值（§4.8）。JSON 沒有無限大，ψ = ∞ 寫成 null，讀取端由 cell_id 還原。
        "knob": cell.knob,
        "knob_value": cell.knob_value_json,
        "train_seed": cell.train_seed,
        "valid": int(generation.get("nonfinite_count", 0)) == 0,
        "metadata": metadata,
        "generation": generation,
        "tstr": tstr_block,
        "trts": trts_block,
        "features": features,
        "memorization": memorization,
        "efficiency": efficiency,
    }


def evaluate_generated_set(
    cell: Cell,
    generated: Split,
    *,
    generation: dict,
    judge: Classifier,
    real_train: Split,
    real_test: Split,
    profile: Profile,
    efficiency: dict,
    metadata: dict,
    conditional: bool = True,
) -> dict:
    """§4.7 的完整評估：TSTR、TRTS、特徵空間指標、記憶化，組成一份 cell JSON。

    `conditional = False` 是無條件格位（C-link 的 `prior`，§4.7 第 3 項）的路徑：
    生成集合的標籤只是佔位，TSTR 與 TRTS 記 null，逐類 PRDC 改用 judge 對每張影像的
    預測當類別，其餘與條件格位完全相同。
    """
    cfg = profile.evaluation
    device = next(judge.parameters()).device
    # `load_generated` 回傳的是 CPU 上的 Split，而 judge 與真實資料在 GPU 上。
    # 在這裡搬一次，四個指標就都拿到同一份、同一個裝置上的張量——
    # 逐個指標各自搬的話，10,000 張影像會來回複製四次。
    generated = generated.to(device)

    if conditional:
        tstr_block: dict | None = tstr(
            generated,
            real_test,
            epochs=cfg.tstr_epochs,
            lr=cfg.tstr_lr,
            batch_size=cfg.tstr_batch_size,
            seed=cell.tstr_seed,
            device=device,
            cosine_decay=cfg.tstr_cosine_decay,
            config=profile.classifier,
        )
        trts_block: dict | None = trts(judge, generated)
        pseudo_labels = None
        labels_source = "conditioning"
    else:
        tstr_block = None
        trts_block = None
        pseudo_labels = predict(judge, generated.images)
        labels_source = "judge"

    with torch.no_grad():
        features = feature_metrics(
            judge, generated, real_test, profile, labels=pseudo_labels, labels_source=labels_source
        )
    memorization = memorization_metrics(cell, generated, real_train, real_test, profile)

    return build_cell_report(
        cell,
        generation=generation,
        tstr_block=tstr_block,
        trts_block=trts_block,
        features=features,
        memorization=memorization,
        efficiency=efficiency,
        metadata=metadata,
    )


__all__ = [
    "CELL_KEYS",
    "build_cell_report",
    "evaluate_generated_set",
    "feature_metrics",
    "memorization_metrics",
]
