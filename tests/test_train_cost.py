# scripts/train_cost.py 的測試（plan.md §4.7 第 5 項、§3.4，Phase 10）。
"""訓練成本的兩種量測在 CPU 上用 smoke profile 跑。

釘住的是：配方清單就是有訓練的模型與變體；訓練 FLOPs 的一步恰好是一次損失加反向（優化器與 EMA 不計），GAN 的一步隨 n_dis
線性增加；短跑紀錄的估計是最快的計時 epoch × 預算 epoch 數，checkpoint 只落在暫存目錄；參考值是記錄種子中位數 epoch 的
最小值；錨點偏離（快或慢）時整批不寫，通過時紀錄搬進 results，第二次什麼都不跑也不覆寫；FLOPs 紀錄永不覆寫；缺口語意與估時。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from conftest import load_script
from genlab import registry
from genlab.config import smoke_profile
from genlab.data import Split
from genlab.eval.efficiency import count_training_gflops
from genlab.matrix import MODELS, VARIANTS
from genlab.utils import read_json, write_json

train_cost = load_script("train_cost")
CPU = torch.device("cpu")


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """紀錄目錄、訓練摘要、暫存根與 checkpoint 目錄都指到 tmp_path；GPU 快照換成固定值（測試機不一定有 nvidia-smi）。"""
    import genlab.training as training_module

    for name, sub in (
        ("TRAIN_COST_FLOPS_DIR", "train_cost/flops"),
        ("TRAIN_COST_TIMING_DIR", "train_cost/timing"),
        ("TRAIN_COST_BATCHES_DIR", "train_cost/batches"),
    ):
        monkeypatch.setattr(train_cost, name, tmp_path / sub)
    monkeypatch.setattr(registry, "TRAIN_RESULTS_DIR", tmp_path / "train")
    monkeypatch.setattr(registry, "ABLATION_TRAIN_DIR", tmp_path / "ablation_train")
    (tmp_path / "staging").mkdir()
    monkeypatch.setattr(train_cost, "STAGING_ROOT", tmp_path / "staging")
    monkeypatch.setattr(training_module, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(train_cost, "gpu_snapshot", lambda: {"name": "test"})
    return tmp_path


def _split(fake_train, copies: int = 2) -> Split:
    """smoke 的批次是 128，數 4 步要 512 張：把 320 張的合成訓練集接兩次。"""
    return Split(images=fake_train.images.repeat(copies, 1, 1, 1), labels=fake_train.labels.repeat(copies))


def test_the_recipes_are_the_trained_models_and_variants() -> None:
    names = registry.trained_recipes()
    expected = {m for m in MODELS if registry.spec(m).family != "ae_prior"} | {n for n, v in VARIANTS.items() if v.trained}
    assert len(names) == len(set(names)) == 30 and set(names) == expected
    assert {"ae_prior_latent", "ae_prior_latent_k1", "cvae_bern_pixel_gmm30"}.isdisjoint(names)
    assert set(train_cost.ANCHORS) <= set(names)


def test_one_counted_step_is_one_loss_and_backward(isolated, fake_train) -> None:
    """VAE 的訓練步是損失、反向、Adam 與 EMA；後兩者是逐元素運算，所以數到的一步恰好是一次損失加反向。"""
    recipe = train_cost.build_recipe("cvae_bern_pixel", smoke_profile(), CPU, smoke=True)
    split = _split(fake_train)
    record = train_cost.count_recipe_flops(recipe, split, CPU)
    net = registry.build_network(recipe.name, recipe.profile)
    batch = recipe.config.batch_size
    one = count_training_gflops(
        lambda: recipe.loss_fn(net, split.images[:batch], split.labels[:batch], torch.Generator().manual_seed(0)).backward()
    )
    assert record["gflops_per_step"] == pytest.approx(one, rel=1e-12)
    assert record["train_flops"] == pytest.approx(one * 1e9 * recipe.budget_steps)
    assert record["counted_steps"] == [2, 4] and record["batch_size"] == batch
    assert record["flops_at_counted_steps"][1] - record["flops_at_counted_steps"][0] == pytest.approx(2 * one * 1e9)
    assert not (isolated / "checkpoints").exists()


def test_a_gan_step_grows_linearly_with_the_discriminator_steps(isolated, fake_train) -> None:
    """一次 G 更新是 n_dis 次 D 步加一次 G 步：n_dis 從 1 到 5 多出的計算量，恰好是從 1 到 2 的 4 倍。"""
    split = _split(fake_train)
    per_step = {
        name: train_cost.count_recipe_flops(train_cost.build_recipe(name, smoke_profile(), CPU, smoke=True), split, CPU)[
            "gflops_per_step"
        ]
        for name in ("cgan_sn_pixel_ndis1", "cgan_sn_pixel", "cgan_sn_pixel_ndis5")
    }
    discriminator_step = per_step["cgan_sn_pixel"] - per_step["cgan_sn_pixel_ndis1"]
    assert discriminator_step > 0
    assert per_step["cgan_sn_pixel_ndis5"] - per_step["cgan_sn_pixel_ndis1"] == pytest.approx(4 * discriminator_step)


def test_the_r1_variant_counts_its_gradient_penalty(isolated, fake_train) -> None:
    """F0 的 R1 對真實影像取梯度：數得出來，而且比基底多（`FlopCounterMode` 的模組追蹤器在這裡會丟錯）。"""
    split = _split(fake_train)
    base, r1 = (
        train_cost.count_recipe_flops(train_cost.build_recipe(name, smoke_profile(), CPU, smoke=True), split, CPU)["gflops_per_step"]
        for name in ("cgan_mlp2014_pixel", "cgan_mlp2014_pixel_r1")
    )
    assert r1 > base > 0


def test_a_timing_run_measures_four_epochs_in_a_temporary_checkpoint_directory(isolated, fake_train, monkeypatch) -> None:
    import genlab.training as training_module

    seen = []
    real_train = train_cost.train

    def spy(**kwargs):  # noqa: ANN003
        seen.append(training_module.CHECKPOINT_DIR)
        return real_train(**kwargs)

    monkeypatch.setattr(train_cost, "train", spy)
    split = _split(fake_train)
    recipe = train_cost.build_recipe("cvae_bern_pixel", smoke_profile(), CPU, smoke=True)
    measured = train_cost.time_recipe(recipe, split, CPU)
    epochs = measured["epoch_seconds"]
    assert len(epochs) == train_cost.WARMUP_EPOCHS + train_cost.TIMED_EPOCHS
    timed = epochs[train_cost.WARMUP_EPOCHS:]
    assert measured["fastest_epoch_seconds"] == min(timed)
    assert measured["median_epoch_seconds"] == sorted(timed)[1]
    assert measured["estimated_train_seconds"] == pytest.approx(min(timed) * recipe.budget_epochs)
    assert measured["steps_per_epoch"] == len(split) // recipe.config.batch_size
    # checkpoint 落在暫存根底下的暫存目錄、結束就刪；正式的 checkpoint 目錄從頭到尾沒被寫到，名字也換回來了
    assert len(seen) == 1 and seen[0].parent == isolated / "staging" and not seen[0].exists()
    assert training_module.CHECKPOINT_DIR == isolated / "checkpoints" and not (isolated / "checkpoints").exists()


def test_the_timing_worker_writes_a_staged_record_with_its_batch(isolated, fake_train) -> None:
    out = isolated / "staged.json"
    code = train_cost.worker_time(
        "cgan_mlp2014_pixel", out, "20260915T000000Z", smoke_profile(), CPU, smoke=True, split=_split(fake_train)
    )
    record = read_json(out)
    assert code == 0 and list(record)[:3] == ["recipe", "family", "batch_id"]
    assert (record["recipe"], record["family"], record["batch_id"]) == ("cgan_mlp2014_pixel", "gan", "20260915T000000Z")
    assert len(record["epoch_seconds"]) == 4 and record["steps_per_epoch"] == smoke_profile().gan2014.budget_updates
    assert record["metadata"]["seeds"]["train"] == 0


def test_the_flops_worker_writes_missing_records_and_never_overwrites(isolated, fake_train) -> None:
    existing = train_cost.flops_path("cvae_bern_pixel")
    write_json(existing, {"recipe": "cvae_bern_pixel", "gflops_per_step": -1.0})
    code = train_cost.worker_flops(
        ["cvae_bern_pixel", "cgan_mlp2014_pixel"], smoke_profile(), CPU, smoke=False, split=_split(fake_train)
    )
    assert code == 0 and read_json(existing)["gflops_per_step"] == -1.0
    record = read_json(train_cost.flops_path("cgan_mlp2014_pixel"))
    assert list(record) == [
        "recipe", "family", "counted_steps", "flops_at_counted_steps", "gflops_per_step", "budget_steps", "train_flops",
        "batch_size", "metadata",
    ]
    assert record["gflops_per_step"] > 0


def test_the_reference_is_the_smallest_median_epoch_over_the_recorded_seeds(isolated) -> None:
    for seed, epochs in enumerate(([2.0, 1.9, 2.1], [1.8, 5.0, 1.85, 1.9], [3.0, 3.0, 3.0])):
        write_json(isolated / "train" / f"cvae_bern_pixel_s{seed}.json", {"model": "cvae_bern_pixel", "epoch_seconds": epochs})
    reference = train_cost.recorded_reference("cvae_bern_pixel")
    assert reference["reference_epoch_seconds"] == pytest.approx(1.875)
    assert reference["source"].endswith("cvae_bern_pixel_s1.json") and len(reference["sources"]) == 3
    assert train_cost.recorded_reference("cgan_sn_pixel_orth") is None


def test_an_anchor_outside_ten_percent_in_either_direction_fails() -> None:
    references = {name: {"reference_epoch_seconds": 10.0} for name in train_cost.ANCHORS}

    def staged(before: float, after: float) -> dict:
        return {
            (role, name): {"fastest_epoch_seconds": value}
            for name in train_cost.ANCHORS
            for role, value in (("before", before), ("after", after))
        }

    assert train_cost.check_anchors(staged(10.9, 9.1), references)[0]
    assert not train_cost.check_anchors(staged(11.5, 10.0), references)[0]
    assert not train_cost.check_anchors(staged(10.0, 8.5), references)[0]
    passed, report = train_cost.check_anchors({}, references)
    assert not passed and report["ddpm_unet_pixel"]["before"]["fastest_epoch_seconds"] is None


REFERENCES = {
    "cvae_bern_pixel": {"reference_epoch_seconds": 2.0, "sources": []},
    "ddpm_unet_pixel": {"reference_epoch_seconds": 40.0, "sources": []},
}
NAMES = ["cvae_bern_pixel", "ddpm_unet_pixel", "cgan_sn_pixel"]


def _fake_launch(fastest: dict[str, float], calls: list):
    """假的子行程：FLOPs 寫一份最小的紀錄；短跑依配方名給固定的最快 epoch，寫出暫存紀錄。"""

    def launch(args: list[str]) -> int:
        calls.append(args)
        if args[0] == "--worker-flops":
            for name in args[1:]:
                write_json(train_cost.flops_path(name), {"recipe": name, "gflops_per_step": 1.0})
            return 0
        name, out, batch_id = args[1], Path(args[3]), args[5]
        value = fastest[name]
        write_json(out, {
            "recipe": name, "family": registry.spec(name).family, "batch_id": batch_id,
            "epoch_seconds": [value * 1.5, value, value * 1.01, value * 1.02], "fastest_epoch_seconds": value,
        })
        return 0

    return launch


def test_a_batch_whose_anchor_drifts_writes_no_timing_record(isolated, capsys) -> None:
    calls: list = []
    fastest = {"cvae_bern_pixel": 2.5, "ddpm_unet_pixel": 40.0, "cgan_sn_pixel": 9.0}
    code = train_cost.do_run(NAMES, smoke_profile(), smoke=False, launch=_fake_launch(fastest, calls), references=REFERENCES)
    assert code == 1
    order = [args[1] for args in calls if args[0] == "--worker-time"]
    assert order == ["cvae_bern_pixel", "ddpm_unet_pixel", "cgan_sn_pixel", "cvae_bern_pixel", "ddpm_unet_pixel"]
    assert not list(isolated.glob("train_cost/timing/*.json")) and not list(isolated.glob("train_cost/batches/*.json"))
    assert len(list(isolated.glob("train_cost/flops/*.json"))) == 3  # FLOPs 與負載無關，照寫
    out = capsys.readouterr().out
    assert "+25.0%" in out and "不寫任何量測紀錄" in out


def test_a_passing_batch_moves_its_records_and_a_second_run_does_nothing(isolated) -> None:
    calls: list = []
    fastest = {"cvae_bern_pixel": 2.05, "ddpm_unet_pixel": 39.0, "cgan_sn_pixel": 9.0}
    code = train_cost.do_run(NAMES, smoke_profile(), smoke=False, launch=_fake_launch(fastest, calls), references=REFERENCES)
    assert code == 0
    [batch_file] = list(isolated.glob("train_cost/batches/*.json"))
    batch = read_json(batch_file)
    assert batch["passed"] and batch["tolerance"] == train_cost.ANCHOR_TOLERANCE
    assert batch["anchors"]["cvae_bern_pixel"]["after"]["deviation"] == pytest.approx(0.025)
    assert batch["order"][0] == "before:cvae_bern_pixel" and batch["order"][-1] == "after:ddpm_unet_pixel"
    for name in NAMES:
        record = read_json(train_cost.timing_path(name))
        assert record["fastest_epoch_seconds"] == fastest[name] and record["batch_id"] == batch["batch_id"]
    assert not any((isolated / "staging").iterdir())  # 暫存目錄搬完就刪

    before = train_cost.timing_path("cgan_sn_pixel").read_text(encoding="utf-8")
    calls.clear()
    code = train_cost.do_run(NAMES, smoke_profile(), smoke=False, launch=_fake_launch(fastest, calls), references=REFERENCES)
    assert code == 0 and calls == []
    assert train_cost.timing_path("cgan_sn_pixel").read_text(encoding="utf-8") == before


def test_missing_prints_nothing_once_both_records_exist(isolated, capsys) -> None:
    train_cost.do_missing(["cvae_bern_pixel"])
    assert capsys.readouterr().out == "flops\tcvae_bern_pixel\ntiming\tcvae_bern_pixel\n"
    write_json(train_cost.flops_path("cvae_bern_pixel"), {})
    write_json(train_cost.timing_path("cvae_bern_pixel"), {})
    train_cost.do_missing(["cvae_bern_pixel"])
    assert capsys.readouterr().out == ""


def test_the_dry_run_estimate_measures_the_anchors_before_and_after(isolated) -> None:
    for name, epoch in (("cvae_bern_pixel", 2.0), ("ddpm_unet_pixel", 40.0), ("cgan_sn_pixel", 9.0)):
        write_json(isolated / "train" / f"{name}_s0.json", {"model": name, "epoch_seconds": [epoch] * 3})
    estimate = train_cost.estimate_seconds(["cgan_sn_pixel"])
    assert [row[0] for row in estimate["timing_rows"]] == [
        "cvae_bern_pixel", "ddpm_unet_pixel", "cgan_sn_pixel", "cvae_bern_pixel", "ddpm_unet_pixel",
    ]
    epochs = train_cost.WARMUP_EPOCHS + train_cost.TIMED_EPOCHS
    expected = epochs * (2 * 2.0 + 2 * 40.0 + 9.0) + 5 * train_cost.SUBPROCESS_SECONDS
    assert estimate["timing_seconds"] == pytest.approx(expected)
    assert estimate["flops_seconds"] == pytest.approx(train_cost.SUBPROCESS_SECONDS + train_cost.FLOPS_SECONDS_PER_RECIPE)
