# Implementation Plan: Foundational Generative Models on MNIST

Baseline DDPM plus four single-variable axes (DDIM sampler, Flow-Matching objective, latent-space diffusion, DiT backbone), evaluated by one shared pipeline. Derived from the study-group proposal「生成模型實作」. This document is normative for the coding agent.

## 0. How to use this document

1. Work through the phases of §5 in order (Phase 0 → Phase 7), tasks in the order listed. A phase is finished when every item of its Acceptance list holds and the work is committed with its CHANGELOG line. Then stop and ask the author whether to start the next phase (§2.4); nothing of the next phase is written before the author says yes. Phase 0 flows straight into Phase 1, so the first stop comes after the baseline DDPM. There is no calendar in this plan; the only waiting is for the author's answer.
2. §2 and §4 are normative for every phase; §6 fixes the experiment matrix; §7 maps the papers to the code; §8 lists what is not built; §9 is the final checklist.
3. Values marked "protocol constant" (collected in §4.9) are changed only by the author. If one looks wrong, say so with numbers and wait.
4. Where the plan is silent, choose the simplest option that keeps the single-variable design intact and state the choice in the task's CHANGELOG line.
5. Build nothing that is not listed here (§8). Produce no file, figure, script or document that no task asks for.
6. `figures.md` is part of the plan; it governs records, figures and the viewing page.

## 1. Project summary

### 1.1 Purpose

Modern image generators combine latent-space diffusion, a Transformer backbone and a Flow-Matching training objective, and all of them rest on DDPM-style training and sampling with classifier-free guidance. The community reads the foundational papers, implements each method, and compares the trade-offs of each technique with one evaluation pipeline. The implementation isolates the individual contribution of each technique: starting from a DDPM baseline, each axis replaces exactly one variable.

### 1.2 What is built

| Item | What changes relative to the baseline | Compared against |
|---|---|---|
| Baseline DDPM | Nothing. Pixel space, U-Net predicts ε, linear β schedule, ancestral sampling, T = 1000 | — |
| Axis A, sampler: DDIM | Sampler only. Deterministic sampler derived from the non-Markovian forward process, run on the baseline weights with fewer steps | Baseline (ancestral) on the same weights |
| Axis B, objective: Flow Matching | Training objective only. The same U-Net regresses the velocity of a linear interpolation path; sampling is an Euler ODE solve | Axis A (DDIM) at the same number of steps. Both are deterministic, but the objective, the probability path it induces and the first-order integrator change together; the gap is not attributable to the objective alone, and the step figure's caption says so |
| Axis C, space: LDM | Operating space only. A small KL-regularised autoencoder compresses images to a latent, and DDPM runs on that latent (no perceptual or adversarial loss) | Baseline (same U-Net configuration, same sampler) |
| Axis D, backbone: DiT | Backbone only. Patchified Transformer with adaLN-Zero conditioning replaces the U-Net; pixel space. Matched on parameter count, not on FLOPs: at d = 256 the DiT costs about 1.3x the U-Net per forward, so the efficiency table reports both | Baseline (same objective, same sampler) |

Shared by all: MNIST loading, class conditioning with classifier-free guidance (random label dropping at training, guided combination at sampling), the training loop, and the evaluation interface.

Deliberate deviation from the proposal's sequence: the proposal adds the guidance module after DDIM and the evaluation module and back-fills it into the baseline. Here guidance is part of the shared conditioning module from Phase 1, so every checkpoint supports guidance and nothing is retrained later; the guidance sweep itself runs in Phase 6.

### 1.3 Evaluation

Primary metric: TSTR (train a classifier on synthetic images, test on the real test set; the same protocol on real images gives the reference value). Secondary: TRTS (train on real, test on synthetic); distribution distance and fidelity/diversity metrics in the feature space of an independently trained encoder; a memorisation check against the training set; compute efficiency (parameter count, FLOPs, training time, generation time). All comparisons use the same training budget, the same guidance weight and three random seeds, reported as mean ± standard deviation; the guidance weight is additionally swept. Outputs: comparison tables and curves, and a code repository with reproduction scripts. The repository stays local for now; nothing in this plan needs a remote.

### 1.4 Constraints

- MNIST only (28×28 grayscale, 10 classes). Everything runs on one GeForce RTX 5070 (12 GB) in minutes to tens of minutes per training run, so that three seeds and the full matrix (§6) are affordable.
- From scratch: models, samplers, losses and metrics are written in this repository with PyTorch primitives (§2.1).
- Not in scope: the integrated configuration (latent + DiT + Flow Matching) and everything in §8.

## 2. Ground rules

### 2.1 From-scratch policy

Allowed dependencies: `torch` (≥ 2.7, CUDA 12.8 build), `torchvision` (only `datasets.MNIST` and `utils.make_grid` / `utils.save_image`), `numpy`, `tqdm`, `matplotlib`, `pytest` (dev). Nothing else without approval.

Written in this repository, never imported from a library: sinusoidal timestep embedding, residual blocks, attention (explicit q/k/v matmul and softmax; `nn.MultiheadAttention`, `nn.TransformerEncoderLayer` and `F.scaled_dot_product_attention` are not used), U-Net, DiT (patchify, adaLN-Zero, unpatchify), autoencoder, classifier CNN, noise schedule, DDPM / DDIM / Euler samplers, classifier-free guidance, Flow-Matching loss, EMA, Fréchet distance (eigendecomposition, no `scipy`), PRDC, the TSTR/TRTS harness, the memorisation check. Basic layers (`nn.Conv2d`, `nn.Linear`, `nn.GroupNorm`, `nn.LayerNorm`, `nn.Embedding`, activations, `nn.BatchNorm2d` inside the classifier) and `torch.utils.flop_counter.FlopCounterMode` are fine. No pretrained weights of any kind; the feature extractor used by the metrics is trained here on real MNIST (§4.7).

### 2.2 Conventions

1. Every file starts with a short comment stating its purpose.
2. Language: identifiers, CLI flags, JSON keys, log fields and this plan are English; prose in the repository (docstrings, comments, README, CHANGELOG, commit messages) is Traditional Chinese. To switch to English prose, change this line and `CLAUDE.md`; nothing else depends on it.
3. Plain, direct prose. No decorative symbols as status markers (no check marks, crosses, warning icons or emoji) anywhere.
4. One name per concept, everywhere; the names are fixed in §4.8.
5. Comments explain the modelling and measurement rationale for a first-year graduate student new to diffusion models: for each key step, what it does and why.
6. `CHANGELOG.md` is the single log. Every task adds one line in the same commit as the work: ``- `YYYY-MM-DD-NN` action — one sentence stating what was done and the conclusion, with numbers if there are any``. Sections `## YYYY-MM-DD`, newest first; `NN` counts that day's entries from `01`; `action` is one of `plan`, `add`, `debug`, `refactor`, `test`, `audit`. Work without its CHANGELOG line is unfinished. The dates are record identifiers, not a schedule.
7. Minimal change: build the minimal working version first, make it fully correct, then extend. Do not implement anything outside this plan without asking.
8. One task per commit where practical; the commit message carries the CHANGELOG line. Never commit weights, data or generated images (§3.3).
9. `CLAUDE.md` contains only a pointer: read `plan.md`; §2 and §2.4 are binding.

### 2.3 Reproducibility

1. Every results JSON carries the `metadata` block of §4.8. A number that cannot be traced to its parameters is not a result.
2. Training seeds are the integers 0, 1, 2. Every other seed is derived as `int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)` (32-bit, accepted by `torch`, `numpy` and `random`) from a string key naming the purpose and the cell (§4.8). Seeds are never hand-picked per cell.
3. Generation uses an explicit `torch.Generator` on the device seeded with the derived seed; training seeds `torch`, `numpy`, `random` and the DataLoader generator from the training seed. Bitwise reproducibility across GPUs is not required; seed provenance is.
4. Every number in a table or figure is produced by `scripts/aggregate.py` from JSON files under `results/`. Tables are never edited by hand.

### 2.4 Gates

1. Stop gate at the end of every phase. When the acceptance checks pass and the results and the CHANGELOG line are committed, the agent stops, gives the author the phase summary named in §5 (headline numbers, the figures the phase produced, every decision taken where the plan was silent, open questions), and ends with the question "Phase N is complete. Start Phase N+1 (name)?". It does not start the next phase until the author answers yes. While waiting it does nothing beyond the finished phase; fixing a problem the author reports in the finished phase needs no new approval. The answer is recorded as a `plan` line in the CHANGELOG. Phase 0 is the one exception and flows straight into Phase 1.
2. Cost gate. Any single invocation projected to exceed 2 GPU-hours (in practice the matrix run of Phase 6) needs a separate go-ahead. Before asking, run the dry run of `run_matrix.py`, which times one representative cell per family and prints the ETA; write the ETA into the CHANGELOG.
3. Long runs are resumable (a cell whose JSON exists is skipped; training checkpoints every epoch) and never overwrite an existing results JSON. If a cell must be recomputed, its old JSON **and its generated set (`generated/{cell_id}.pt` and `generated/{cell_id}.json`)** are deleted in a commit whose CHANGELOG line says why, then the cell is re-run. Deleting only the JSON would silently re-evaluate stale images under a new `git_commit`, so the generated-set sidecar records `git_commit` and `run_matrix.py` treats a set whose recorded commit differs from the current one as missing.

### 2.5 Tests

`pytest` under `tests/`, CPU-only. Unit tests run in under three minutes. One end-to-end smoke test (`tests/test_smoke.py`, marker `smoke`, under five minutes on CPU) runs train → generate → evaluate → aggregate in a temporary directory with the smoke profile defined once in `config.py`; every script exposes the profile as `--smoke`. Run all tests before every commit; extend the smoke test whenever a model or metric is added.

The smoke profile: 512 training images, 1 epoch, T = 50 with the β endpoints rescaled by the rule of §4.3 (2e-3 → 0.4, so √ᾱ̄_T ≈ 3e-3 as in the protocol and a schedule-indexing error still shows), 10 generated images per class, 10 sampler steps, TSTR for 2 epochs, PRDC with k = 5, memorisation against the 512 training images, EMA decay 0.9 (at 4 optimiser steps the protocol's 0.999 would leave the sampled weights 99.6 % initialisation), tiny networks: U-Net base channels 16, DiT d = 32 and N = 2, autoencoder channels 8/16/32 trained for 2 epochs, judge trained for 2 epochs on the fixture with the ≥ 99.0 % gate of §4.5 disabled. All of it runs on the synthetic fixture of Phase 0, never on downloaded data, so a fresh clone passes without a network.

## 3. Environment and repository

### 3.1 Toolchain

- `uv` manages the environment; Python 3.12 (`.python-version`).
- PyTorch ≥ 2.7 and torchvision ≥ 0.22 from the `cu128` index. The RTX 5070 is a Blackwell GPU (compute capability 12.0, `sm_120`); wheels built for older CUDA versions fail at the first kernel launch. The NVIDIA driver must support CUDA 12.8.
- `scripts/env_check.py` prints torch / CUDA / cuDNN versions, GPU name, `torch.cuda.get_device_capability()`, `torch.cuda.get_arch_list()` and free VRAM, runs a small matmul and a convolution on the GPU, and exits non-zero if CUDA is unavailable or `sm_120` is not in the arch list. Run it first on a new machine.
- Numerics: fp32 with TF32 enabled. The `allow_tf32` flags are deprecated from PyTorch 2.9 on, so one `setup_numerics()` in `utils.py` sets `torch.backends.cuda.matmul.fp32_precision = "tf32"` and `torch.backends.cudnn.conv.fp32_precision = "tf32"`, falling back to the old flags only when the new attributes are absent (never both). Every script calls it at start. Batch 128 for training, batch 1000 for generation (2000 effective under guidance); if a generation batch does not fit, halve it and record the batch size in the metadata. On the reference machine the resolved environment is Python 3.12.13, torch 2.11.0+cu128, torchvision 0.26.0+cu128 (the newest the cu128 index carries for cp312 win_amd64), `sm_120` present in `get_arch_list()`.

`pyproject.toml`:

```toml
[project]
name = "genlab"
version = "0.1.0"
description = "MNIST 上的生成模型實作：DDPM 基準與四個單一變因軸向（DDIM／Flow Matching／LDM／DiT）及共用評估流程"
requires-python = ">=3.12"
dependencies = ["torch>=2.7", "torchvision>=0.22", "numpy", "tqdm", "matplotlib>=3.9"]

[dependency-groups]
dev = ["pytest"]

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-cu128" }]
torchvision = [{ index = "pytorch-cu128" }]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/genlab"]
```

`uv sync` installs the package in editable mode; scripts import `genlab` directly. `genlab` is a working name the author may change once, in Phase 0.

### 3.2 Layout

```
.
├── plan.md  CLAUDE.md  CHANGELOG.md  README.md
├── pyproject.toml  uv.lock  .python-version  .gitignore
├── src/genlab/
│   ├── config.py          # dataclasses (UNetConfig, DiTConfig, AEConfig, ClassifierConfig, TrainConfig, EvalConfig), smoke profile
│   ├── data.py            # MNIST download with fallback mirrors, [-1, 1] tensors, per-class subsets, seeded loaders, uint8 round trip
│   ├── nn/                # embeddings.py, blocks.py, unet.py, dit.py, autoencoder.py, classifier.py
│   ├── diffusion/         # schedule.py, cfg.py, ddpm.py, ddim.py, flow.py, latent.py
│   ├── training.py        # shared loop: seeding, AdamW, grad clipping, EMA, checkpoints, resume, CSV log, timing
│   ├── generate.py        # generated set for one cell → uint8 file + sidecar JSON
│   ├── eval/              # classifier_metrics.py (TSTR, TRTS), feature_metrics.py (features, FD, PRDC), memorization.py, efficiency.py, report.py
│   ├── matrix.py          # cells of §6, cell ids, derived seeds
│   └── utils.py           # metadata block, JSON io, timing, image grids
├── scripts/               # env_check.py, model_report.py, reference.py, train.py, train_ae.py, sample.py, evaluate.py, run_matrix.py, aggregate.py, reproduce.sh
├── tests/
├── results/               # cells/  train/  reference/  tables/   (JSON and tables tracked)
├── figures/               # tracked
└── checkpoints/ data/ samples/ generated/   # ignored
```

### 3.3 Artifacts

Tracked: `results/**/*.json`, `results/tables/*`, `figures/**/*.png`, `figures/index.html`, `figures/figures_log.json`. Ignored: `checkpoints/`, `data/`, `samples/`, `generated/`, `*.pt`, `.venv/`.

Checkpoints: `checkpoints/{model}_s{train_seed}_last.pt` (overwritten every epoch; the resume point) and `checkpoints/{model}_s{train_seed}.pt` (written once at the end of the budget; used by sampling and evaluation), both holding `model`, `ema`, `optimizer`, `step`, `epoch`, `config`, `train_seed`; the autoencoder as `checkpoints/ae_s{train_seed}.pt` including `scale_factor`; the judge as `checkpoints/judge.pt`. Generated sets: `generated/{cell_id}.pt` (uint8 images, int64 labels) with `generated/{cell_id}.json` (metadata, generation seconds, batch size). Sample grids from `sample.py` go to `samples/` unless `--out` names a path under `figures/`.

### 3.4 CLI contract

```
uv run python scripts/env_check.py
uv run python scripts/model_report.py --model ddpm_unet_pixel                 # → results/reference/unet_params.json
uv run python scripts/model_report.py --model ddpm_dit_pixel --match-unet     # → results/reference/dit_matching.json
uv run python scripts/reference.py --judge | --ceiling | --sanity | --all     # judge, real ceiling, metric sanity
uv run python scripts/train.py --model ddpm_unet_pixel --train-seed 0 [--resume]
uv run python scripts/train_ae.py --train-seed 0
uv run python scripts/sample.py --checkpoint checkpoints/ddpm_unet_pixel_s0.pt --sampler ddim --steps 50 --w 2.0 [--out PATH]
uv run python scripts/evaluate.py --cell ddpm_unet_pixel-ddim50-w2.0-s0
uv run python scripts/run_matrix.py --list | --dry-run | --run [--filter GLOB] | --missing
uv run python scripts/aggregate.py
bash scripts/reproduce.sh [--dry-run] [--from STAGE]
uv run pytest [-m "not smoke"]
```

Every script accepts `--smoke`, prints its full configuration at start, writes its JSON at the end, and exits non-zero on any failed assertion. `run_matrix.py --run` skips cells whose JSON exists and generated sets that exist; there is no overwrite mode.

## 4. Shared specifications (normative)

### 4.1 Data

MNIST through `torchvision.datasets.MNIST`, downloaded with fallback mirrors (md5-verified). Images are float tensors in [-1, 1] of shape (N, 1, 28, 28); labels int64 in 0–9. Train split 60,000, test split 10,000. `per_class_subset(split, n_per_class, seed)` returns a seeded, class-balanced subset. Generated sets are stored as uint8 and mapped back to [-1, 1] by the same code path as real data.

### 4.2 Class conditioning and classifier-free guidance

- One embedding table with 11 entries: classes 0–9 and the null token 10.
- Training: with probability `p_uncond = 0.1`, independently per sample, the label is replaced by the null token. This applies to all four trained models.
- Sampling: `guided = out_u + w * (out_c - out_u)`; `w = 1` is conditional only (the doubled forward pass is skipped), `w = 0` unconditional. This convention (`w = 1` means no guidance; `w = 1 + w_paper` in the CFG paper's notation) is used everywhere.
- The guided quantity is ε for DDPM / DDIM and the velocity v for Flow Matching. One function `guided_prediction(model, x, t, y, w)` in `diffusion/cfg.py` serves all samplers; conditional and unconditional inputs are concatenated along the batch dimension and evaluated in one forward pass.

### 4.3 Noise schedule

Linear β from 1e-4 to 0.02 over T = 1000 steps. Whenever T departs from 1000 (only the smoke profile does), the endpoints scale with it as `beta_start = 1e-4 · (1000 / T)` and `beta_end = 0.02 · (1000 / T)`, so that ᾱ̄_T stays near zero and the forward process still reaches noise; holding the endpoints fixed at T = 50 would leave √ᾱ̄_T ≈ 0.78 and make the test blind to schedule-indexing errors. Precomputed: β_t, α_t, ᾱ_t, √ᾱ_t, √(1 − ᾱ_t), posterior mean coefficients and posterior variance β̃_t = β_t (1 − ᾱ_{t−1}) / (1 − ᾱ_t). `q_sample(x0, t, ε) = √ᾱ_t · x0 + √(1 − ᾱ_t) · ε`. Training draws integer timesteps uniformly from 0…T−1.

### 4.4 Models

U-Net (baseline, axes A, B, C). Initial conv; three resolution levels with channel multipliers (1, 2, 4) on `base_channels = 64`; two residual blocks per level on the down path and two on the up path, so the six pushed skips are consumed exactly (the initial conv's output is not a skip); GroupNorm(8) and SiLU; a sinusoidal timestep embedding passed through an MLP (256-d), plus the class embedding (256-d, null token included) added to the MLP output, the sum being the conditioning vector each residual block projects and adds to its hidden state; self-attention with 4 heads at the second level and in the bottleneck; skip connections by concatenation; strided-conv downsampling; nearest-neighbour upsampling followed by a conv. Output channels equal input channels; the network predicts ε (or v for axis B). `Upsample` interpolates to the spatial size of the skip tensor it is concatenated with, not to a fixed ×2, so one class works on 28×28 (levels 28 → 14 → 7) and on 7×7 (levels 7 → 4 → 2). Expected size about 12 M parameters; the measured count is recorded in `results/reference/unet_params.json` and is the target for DiT matching.

DiT (axis D). Input 1×28×28; patch size 2 gives 196 tokens of dimension 4; linear patch embedding to hidden size d; fixed 2-D sin-cos positional embedding (implemented in `nn/embeddings.py`); N blocks. Each block: adaLN-Zero modulation `Linear(d → 6d)` applied to `SiLU(c)` with `c = t_emb + y_emb`, producing (shift, scale, gate) for the attention branch and for the MLP branch; LayerNorm without affine parameters; explicit multi-head self-attention; MLP with ratio 4 and GELU. The gate projections and the final layer are zero-initialised, so every block is the identity and the network output is exactly zero at initialisation. Final layer: adaLN (shift, scale), linear map to `p·p·C`, unpatchify. Timestep embedding: sinusoidal 256-d followed by an MLP to d; class embedding with the null token. The network predicts ε only (no learned-variance head), so the objective is identical to the baseline's. Starting point d = 256, heads = 4, N = 10; N (or d) is adjusted in Phase 5 until the parameter count is within ±10 % of the measured U-Net count.

Autoencoder (axis C, stage 1). Encoder: conv 1 → 32 at 28×28, stride-2 conv to 64 at 14×14, stride-2 conv to 128 at 7×7, each followed by GroupNorm + SiLU and one residual block, then a 1×1 conv to 2·z_ch channels (μ, log σ²). Decoder mirrors the encoder. Latent: z_ch = 4 at 7×7 (196 numbers per image). The decoder is trained on a reparameterised sample `z = μ + σ · ε`. Loss per image: MSE summed over pixels plus β_kl · KL(N(μ, σ²) ‖ N(0, I)) summed over latent dimensions, averaged over the batch; β_kl = 1e-4. No perceptual loss, no discriminator. The decoder's last layer is linear (no tanh), since the loss is an MSE against targets already in [-1, 1]. After training, `scale_factor = 1 / std(z)` (one scalar over posterior-sampled latents of the training set, one seeded pass with `subset_seed = sha(f"ae_scale|s{train_seed}")`) is stored in the checkpoint. Diffusion training targets are posterior samples times `scale_factor`, drawn **on the fly at every optimiser step** with the autoencoder frozen in `eval()` under `torch.no_grad()`; the encoder forward is part of the diffusion loop and is therefore counted in axis C's `train_seconds`, while stage-1 cost stays separate in `ae_train_seconds`. At sampling time the decoder receives the sampler's output divided by `scale_factor`.

Classifier (judge, TSTR, TRTS). Three conv blocks (32, 64, 128 channels; BatchNorm, ReLU), max-pool after the first two only (28 → 14 → 7, the third block keeps 7×7), adaptive average pooling to 4×4, FC 2048 → 256 (ReLU) → dropout 0.5 → 10. Pooling three times would give 3×3 and make the adaptive pool an upsample, which adds nothing and would still report 128 · 4 · 4 = 2048. The 256-d activation after the ReLU, extracted in eval mode, is the feature space of §4.7. The same architecture serves as the judge (trained once on the full real training set) and as the fresh classifier of every TSTR cell.

### 4.5 Training budget (protocol constant)

Identical for the four diffusion networks: batch 128 with `drop_last`, 40 epochs over the 60,000 training images (18,720 optimiser steps), AdamW lr 2e-4, betas (0.9, 0.999), weight decay 0, no warm-up, gradient-norm clipping 1.0, EMA decay 0.999 updated every step, loss = mean squared error between prediction and target. Sampling and evaluation always use the EMA weights. Checkpoint every epoch to `_last.pt` and once at the end to `{model}_s{seed}.pt`; `--resume` continues from `_last.pt`. The training log is a CSV of per-step loss and per-epoch wall-clock; `results/train/{model}_s{seed}.json` summarises it (final loss, mean loss of the last epoch, total seconds, steps, metadata). Data order, initialisation, timestep draws, noise and label dropping all derive from the training seed.

Autoencoder: batch 128, 30 epochs, Adam lr 1e-3, no EMA; its training time is reported separately and added to the axis C total. Judge: full real training set, 20 epochs, Adam lr 1e-3 with cosine decay, batch 64, seed 12345; test accuracy must be at least 99.0 %.

### 4.6 Samplers and generation

| Name | Used by | Definition | Steps in the protocol |
|---|---|---|---|
| `ancestral` | baseline, axis C, axis D | DDPM reverse process: posterior mean from ε̂, plus √β̃_t · z for t > 0 | 1000 |
| `ddim` | axis A (baseline weights) | Song et al. update with η = 0 on a uniform timestep subsequence (linspace over 0…T−1, rounded, de-duplicated, descending; the last step maps to ᾱ = 1) | 10, 20, 50, 100 |
| `euler` | axis B | Euler integration of dx/dt = v̂(x, t) from t = 0 (noise) to t = 1 (data) with uniform step 1/N | 10, 20, 50, 100 |

NFE per image = steps × (2 if w ≠ 1 else 1). Samplers never clip x̂0 or intermediate states, and they never clamp their own output: clamping to [-1, 1] and the uint8 quantisation happen once in `generate.py`, on the **pixel** tensor, which for axis C means after unscale and decode. Clamping a sampler's output would truncate a latent whose `scale_factor` makes it roughly unit-variance, saturating the 31.7 % of coordinates with |z| > 1 and degrading axis C in a way no legibility check would catch. Every sampler takes an explicit `shape` and an optional initial tensor `x_init` (default: Gaussian noise of that shape from the generator), since it cannot know whether it is in pixel or latent space. Generation batch 1000; outputs are quantised to uint8 and saved with labels (§3.3); each set holds exactly 1000 images per class unless `--smoke`. Generation wall-clock is measured around the sampler call only.

Latent models: `LatentWrapper` exposes `encode(x, sample=True)` (posterior sample, or the mean with `sample=False`) followed by the scale factor, lets any sampler run in latent space, and applies unscale and `decode`. Samplers do not know whether they are in pixel or latent space.

Flow Matching: path `x_t = (1 − t) · x_0 + t · x_1` with `x_0 ~ N(0, I)` and `x_1` the data, `t ~ U[0, 1)`; target velocity `u = x_1 − x_0`; loss `‖v_θ(x_t, t, y) − u‖²`. The U-Net receives `t · 1000` as the input to its sinusoidal embedding (the embedding accepts float input). Euler: `x ← x + (1/N) · guided_v(x, t, y, w)` for t = 0, 1/N, …, (N−1)/N.

### 4.7 Evaluation protocol (protocol constants)

Input: one generated set (10,000 images, 1000 per class). Output: one cell JSON (§4.8).

1. TSTR (primary). Train a fresh classifier on the generated set: 20 epochs, Adam lr 1e-3 with cosine decay, batch 64, seed derived from the cell. Report accuracy on the real test set, overall and per class, plus the confusion matrix. Reference lines, computed once by `scripts/reference.py --ceiling`: the real ceiling (the same protocol on a real training subset of 1000 per class, indices 0, 1, 2, mean ± std) and the judge's test accuracy.
2. TRTS. Judge accuracy on the generated set with the conditioning labels as ground truth, overall and per class. Reference: judge accuracy on the real test set.
3. Feature-space metrics in the judge's 256-d space. FD between the generated set and the real test set: means and covariances in float64; the trace of the matrix square root through the symmetric sandwich Σ_r^{1/2} Σ_g Σ_r^{1/2}. Building Σ_r^{1/2} needs eigenvectors, so it uses `torch.linalg.eigh` (eigenvalues clamped at 0, then V diag(√λ) Vᵀ); the sandwich's eigenvalues then come from `torch.linalg.eigvalsh`, also clamped at 0 before the square root, because a rank-deficient Σ passed directly in (the unit tests, and smoke mode where 100 samples span at most 99 of 256 dimensions) puts the smallest eigenvalues within a few orders of magnitude of the float64 error floor. The ridge 1e-6 is added inside `feature_stats`, so `frechet_distance(μ1, Σ1, μ2, Σ2)` is exact for the statistics it is given. The reported finite-sample floor is the 10,000-vs-10,000 real-vs-real row of `--ceiling`, not the 5,000-vs-5,000 row of `--sanity`, whose bias is about twice as large. PRDC (precision, recall, density, coverage) per class with k = 5 against the real test images of that class. NND_k is the distance to the k-th nearest **other** reference point (self excluded) and membership uses `≤`; this convention makes density of two identical sets exactly (k + 1) / k = 1.2, whereas including self would give 1.0, a 20 % shift in the fidelity column that does not cancel across cells. The four top-level scalars in the schema are the unweighted mean of the ten per-class values; no pooled 10,000-vs-10,000 PRDC is computed. Density is the fidelity number and coverage the diversity number in the tables. Per-class reference sets are the real test images, which run from 892 (class 5) to 1135 (class 1) against exactly 1000 generated, so per-class radii are not exactly comparable across classes; the class mean is, and it is the same convention in every cell. Caveat carried into every table caption: relative numbers in an MNIST-specific, classifier-derived feature space, not comparable with published Inception-FID or DINO-based values.
4. Memorisation. For every generated image, the L2 distance in pixel space ([0, 1] scale) to its nearest neighbour in the 60,000 training images, computed in chunks on the GPU. Threshold τ_mem = the 1st percentile of the same distances for **one half** of the real test set (5,000 images, split by a seeded permutation); the null rate is then measured on the **other half**. Calibrating and reporting on the same 5,000 images would make the null exactly 1.00 % by construction, so neither the sanity number nor the unit test could fail even with the wrong units or the wrong split; split-half makes "about 1 %" falsifiable at a binomial 1σ of √(0.01 · 0.99 / 5000) = 0.14 pp. Report `mem_rate` = the fraction of generated images below τ_mem, the minimum and the median distance. Captions call this the train-set proximity rate and note the guidance confound: CFG at large w sharpens toward prototypical digits, which sit closer to the dense core of the training set, so `mem_rate` rises with w for reasons unrelated to copying. For cells with `w = w_main` and `train_seed = 0` only, also write `figures/memorization/{cell_id}.png` with the 16 closest (generated, training) pairs; across the matrix that is 11 cells (the ddim and euler step families each contribute three beyond the five main-configuration cells).
5. Efficiency. Parameter count of the diffusion network, plus `params_ae` and `params_decoder` for axis C (the main table's parameter column stays the diffusion network, with the autoencoder in an adjacent axis-C-only column, so that the parameter and the time conventions agree); forward FLOPs of one network call at batch 1 via `FlopCounterMode` (axis C: diffusion network and decoder separately, and the per-image total accounting for NFE); NFE per image; training seconds for the shared budget (axis C adds the autoencoder); generation seconds for the 10,000-image set and per image; GPU name.

Guidance grid and main weight: `w_grid = {1.0, 1.5, 2.0, 3.0, 5.0, 8.0}`, `w_main = 2.0`. The main table compares all models at `w_main`; the curves use `w_grid`.

### 4.8 Names, cell ids, seeds, schema

Models: `ddpm_unet_pixel`, `fm_unet_pixel`, `ddpm_unet_latent`, `ddpm_dit_pixel`. Samplers: `ancestral`, `ddim`, `euler`. Cell id: `{model}-{sampler}{steps}-w{w}-s{train_seed}` with `w` printed to one decimal, e.g. `ddpm_unet_pixel-ancestral1000-w2.0-s0`, `fm_unet_pixel-euler50-w1.0-s2`. Fixed names: `judge`, `real_ceiling`, `fd`, `density`, `coverage`, `mem_rate`, `nfe`, `train_seed`, `gen_seed`, `tstr_seed`, `w`, `steps`, `cell`, `axis` (baseline, A, B, C, D). The axis follows from the (model, sampler) pair and is tabulated here because it is not derivable from anything else: (`ddpm_unet_pixel`, `ancestral`) is baseline, (`ddpm_unet_pixel`, `ddim`) is A, (`fm_unet_pixel`, `euler`) is B, (`ddpm_unet_latent`, `ancestral`) is C, (`ddpm_dit_pixel`, `ancestral`) is D. Because `w` is printed to one decimal, constructing a cell id asserts `float(f"{w:.1f}") == float(w)`; without it a run at w = 2.25 would collide with the w = 2.2 id and, under the never-overwrite rule, be silently skipped and inherit the other cell's numbers.

Seeds: `train_seed ∈ {0, 1, 2}`. All three latent models use `ae_s0`, so axis C's spread measures the diffusion stage alone and its ± columns mean the same thing as every other row; stage-1 variance is deliberately not measured, and the README says so. `gen_seed = sha(f"gen|{model}|s{train_seed}")` — one noise draw per trained network, shared across the step and the w grids, so that the deterministic samplers' curves are paired and the point-to-point differences are not contaminated by Monte-Carlo noise of the same order as the finite-sample FD floor. `tstr_seed = sha("tstr|" + cell_id)` still varies per cell. Real ceiling index s: `subset_seed = sha(f"real_ceiling|subset|{s}")`, `tstr_seed = sha(f"real_ceiling|tstr|{s}")` — the index is interpolated, otherwise all three indices coincide and the ceiling's standard deviation is identically zero. Judge seed 12345.

Cell JSON, `results/cells/{cell_id}.json`:

```
{
  "cell_id", "model", "axis", "sampler", "steps", "w", "train_seed",
  "metadata": {"start_timestamp", "end_timestamp", "argv", "git_commit", "torch", "cuda", "cudnn", "gpu",
               "config", "seeds": {"train", "gen", "tstr"}, "checkpoint", "generated_file", "generation_batch"},
  "tstr":         {"accuracy", "per_class", "confusion", "train_accuracy"},
  "trts":         {"accuracy", "per_class"},
  "features":     {"fd", "prdc": {"precision", "recall", "density", "coverage", "k", "per_class"}},
  "memorization": {"tau", "mem_rate", "min_dist", "median_dist"},
  "efficiency":   {"params", "params_ae", "params_decoder", "gflops_forward", "gflops_decoder", "nfe", "train_seconds", "ae_train_seconds",
                   "gen_seconds", "gen_seconds_per_image"}
}
```

Reference JSONs in `results/reference/`: `judge.json`, `real_ceiling.json`, `metric_sanity.json`, `unet_params.json`, `dit_matching.json`. Training summaries in `results/train/`. Tables in `results/tables/`, figures in `figures/`.

### 4.9 Protocol constants (changed only by the author)

T = 1000 with linear β 1e-4 → 0.02; `p_uncond = 0.1`; `w_grid`, `w_main = 2.0`; step grid {10, 20, 50, 100}; the training budget of §4.5; EMA 0.999; the U-Net configuration of §4.4; DiT tolerance ±10 %; `z_ch = 4`, `β_kl = 1e-4`; 1000 generated images per class; the TSTR recipe; PRDC k = 5; memorisation percentile 1 with split-half calibration; one shared autoencoder `ae_s0` for all three axis C seeds; training seeds {0, 1, 2}; the real test set as the reference set for FD and PRDC.

## 5. Phases

Cells evaluated during Phases 2–5 are ordinary matrix cells (§6) written to `results/cells/`; the matrix run of Phase 6 skips them. `scripts/aggregate.py` always writes `results/tables/all_cells.csv` (every cell JSON, one row each) and `results/tables/main_table.md` (whatever main-configuration cells exist so far, with the reference rows), so the phase summaries quote those files.

### Phase 0: Bootstrap

Goal: an installable, testable empty project on the RTX 5070.

1. Initialise git; create the layout of §3.2 (empty modules with header comments), `pyproject.toml`, `.python-version`, `.gitignore`; `uv sync`; commit `uv.lock`.
2. `CLAUDE.md` (pointer, §2.2 item 9), `CHANGELOG.md` with its header and the first `plan` line, `README.md` stub (purpose, environment, commands).
3. `scripts/env_check.py`; run it on the target machine.
4. `config.py` (defaults of §4 and the smoke profile), `utils.py` (metadata block), `matrix.py` (cell ids, derived seeds). Tests: seed derivation is deterministic and distinct for distinct keys; the metadata block has every key of §4.8; `tests/conftest.py` provides a small synthetic MNIST-like fixture so unit tests never download data.

Acceptance: `env_check.py` passes and prints `sm_120`; `uv run pytest` green; one commit per task with its CHANGELOG line. No stop; continue with Phase 1.

### Phase 1: Shared modules and the baseline DDPM

Goal: a class-conditional DDPM on MNIST, trained with the shared loop, sampled with ancestral sampling, guidance available.

1. `data.py` (§4.1). Tests: value range and shapes, subset balance and determinism, uint8 round trip.
2. `nn/embeddings.py`, `nn/blocks.py`, `nn/unet.py` (§4.4); `scripts/model_report.py`. Tests: output shape equals input shape for (B, 1, 28, 28) and (B, 4, 7, 7); the attention block equals a naive per-head loop. Run `model_report.py --model ddpm_unet_pixel` → `results/reference/unet_params.json`.
3. `diffusion/schedule.py`, `diffusion/ddpm.py` (loss, `ancestral_sample`), `diffusion/cfg.py`. Tests: ᾱ strictly decreasing with ᾱ_0 = 1 − β_0; posterior variance non-negative; `q_sample` with a supplied ε reproduces `√ᾱ_t · x0 + √(1 − ᾱ_t) · ε` for t ∈ {0, T − 1}; guidance with `w = 1` equals the conditional forward, `w = 0` the unconditional, `w = 3` equals `u + 3 (c − u)` from two separate passes.
4. `training.py`, `scripts/train.py` (§4.5). Tests: a two-epoch smoke training on the fixture is deterministic for the same seed and, interrupted after one epoch and resumed, reaches the same step count; EMA after one update equals `decay · old + (1 − decay) · new`.
5. `generate.py`, `scripts/sample.py` (10×8 class grid). Tests: a generated set round-trips through the loader; the same `gen_seed` gives identical uint8 output on CPU.
6. `nn/classifier.py`, `scripts/reference.py --judge` → `checkpoints/judge.pt`, `results/reference/judge.json`.
7. Train the baseline with `train_seed = 0` and the full budget; grids at w ∈ {1, 2, 5}; sanity check: judge accuracy on 1000 generated images at `w = 2`.
8. `tests/test_smoke.py`: train → generate → judge accuracy with the smoke profile.

Acceptance: all tests green including the smoke test; judge test accuracy ≥ 99.0 %; `results/train/ddpm_unet_pixel_s0.json` written; grids show legible digits of the requested classes; judge accuracy on the sanity set ≥ 95 %; `checkpoints/ddpm_unet_pixel_s0.pt` holds EMA weights and the configuration.

Stop: post final loss, training wall-clock, parameter count, the three grids, the sanity accuracy, and any decision taken where the plan was silent; ask "Phase 1 (baseline DDPM) is complete. Start Phase 2 (axis A DDIM and the evaluation module)?".

### Phase 2: Axis A (DDIM) and the evaluation module

Goal: DDIM on the baseline weights, the complete evaluation pipeline, and the first comparison.

1. `diffusion/ddim.py`. Tests: the timestep subsequence is unique, descending, starts at T − 1, and its last pair maps to ᾱ_prev = 1; with η = 1 on the full sequence the DDIM mean and σ equal the DDPM posterior mean and √β̃_t for random x_t, ε̂, t; η = 0 is deterministic.
2. `eval/classifier_metrics.py`, `eval/feature_metrics.py`, `eval/memorization.py`, `eval/efficiency.py`, `eval/report.py`, `scripts/evaluate.py` (cell id → generate if missing → evaluate → JSON). Tests: FD of identical statistics is 0, and FD between two Gaussians given as (μ, Σ) with diagonal Σ equals `‖μ1 − μ2‖² + Σ_i (σ1,i − σ2,i)²` with σ_i = √Σ_ii (relative tolerance 1e-6); PRDC of identical sets gives precision = recall = coverage = 1 and density = (k + 1) / k = 1.2 exactly; a purely shrunken set raises precision while lowering coverage and recall (the mode-collapse signature) and a purely shifted set lowers precision, the two tested separately because together they cancel and pin no metric's sign; TSTR on a real 1000-per-class copy lands near the real ceiling and near 10 % with shuffled labels; TRTS on that copy lands near the judge's real test accuracy and near 10 % with shuffled labels; memorisation flags 100 % when the generated set is a copy of training images and about 1 % when it is the calibration set itself; `FlopCounterMode` on `Linear(in, out)` at batch 1 reports `2 · in · out`; TSTR on the fixture runs end to end; the JSON has every key of §4.8.
3. `scripts/reference.py --ceiling` → `results/reference/real_ceiling.json` (real ceiling mean ± std, judge references, and a real-vs-real row: real training subset of 1000 per class against the real test set for FD and PRDC); `--sanity` → `results/reference/metric_sanity.json` (FD real-vs-real on disjoint halves of the test set, FD noise-vs-real, PRDC real-vs-real, memorisation rate of the test set).
4. Evaluate `ddpm_unet_pixel-ancestral1000-w2.0-s0` and `ddpm_unet_pixel-ddim{10,20,50,100}-w2.0-s0`; first version of `scripts/aggregate.py`.
5. Extend the smoke test with DDIM sampling and `evaluate.py --smoke`.

Acceptance: tests green; reference and sanity JSONs committed (real-vs-real FD small, noise-vs-real FD large, real-vs-real PRDC near 1); the five cells exist in `all_cells.csv`; DDIM at 100 steps is within 2 pp of ancestral on TSTR (if not, verify the subsequence, the ᾱ indexing and the η = 1 identity first; if those hold, record the gap as a result); generation seconds fall with the step count.

Stop: post the five rows, the real ceiling and the sanity numbers; ask "Phase 2 (axis A and the evaluation module) is complete. Start Phase 3 (axis C, latent diffusion)?".

### Phase 3: Axis C, latent diffusion

Goal: KL-regularised autoencoder, then DDPM on its latent with the baseline U-Net configuration.

1. `nn/autoencoder.py`, `scripts/train_ae.py` → `checkpoints/ae_s0.pt`, `results/train/ae_s0.json` (test-set reconstruction MSE and PSNR, latent std, KL term, training seconds). Tests: encode and decode shapes; the KL closed form is 0 for μ = 0 and log σ² = 0 and matches a hand computation for a random case.
2. Reconstruction gate, on `ae_s0`, which is the only autoencoder the matrix uses: TSTR of a real training subset passed through `encode(sample=True)` → decode (the sampling path decodes sample-like latents, so the gate must too) within 1.0 pp of the real ceiling; judge accuracy on reconstructed test images within 0.5 pp of the judge's real test accuracy. If the gate fails, stop and report the numbers with a proposed `β_kl` or epoch count; both are protocol constants, so the author decides; then retrain once and re-run the gate.
3. `diffusion/latent.py`. The latent U-Net uses the baseline `UNetConfig` with `in_channels = out_channels = 4`. Tests: encode (mean) → unscale → decode reproduces the autoencoder's own mean reconstruction; a forward on (B, 4, 7, 7) returns (B, 4, 7, 7).
4. Train `ddpm_unet_latent`, `train_seed = 0`; grid; evaluate `ddpm_unet_latent-ancestral1000-w2.0-s0` (efficiency reports network and decoder FLOPs separately, plus autoencoder training seconds).
5. Extend the smoke test with a tiny autoencoder and latent model.

Acceptance: gate passed and recorded; the latent model produces legible class-conditional digits; the cell JSON is complete; per-image FLOPs of the latent model are below the baseline's (ratio in the CHANGELOG).

Stop: post the gate numbers, the grid and the latent row next to the baseline row; ask "Phase 3 (axis C, latent diffusion) is complete. Start Phase 4 (axis B, Flow Matching)?".

### Phase 4: Axis B, Flow Matching

Goal: the same U-Net trained with the Flow-Matching objective and sampled with Euler, compared with DDIM at matched steps.

1. `diffusion/flow.py` (§4.6). Tests: with a stand-in model returning the exact constant velocity `x1 − x0` and `x_init = x0`, Euler in float64 with N ∈ {1, 10, 50} recovers `x1` to 1e-6; NFE equals steps × (2 if w ≠ 1 else 1); the loss at the true velocity is 0.
2. Train `fm_unet_pixel`, `train_seed = 0`.
3. Evaluate `fm_unet_pixel-euler{10,20,50,100}-w2.0-s0`.
4. Extend the smoke test with a tiny Flow-Matching model.

Acceptance: tests green; Flow Matching at 100 steps gives legible digits with TRTS ≥ 95 %; the four rows exist.

Stop: post the DDIM and Euler rows side by side per step count; ask "Phase 4 (axis B, Flow Matching) is complete. Start Phase 5 (axis D, DiT)?".

### Phase 5: Axis D, DiT backbone

Goal: a parameter-matched DiT trained with the DDPM objective in pixel space, compared with the U-Net baseline.

1. `nn/dit.py` (§4.4). Tests: `unpatchify(patchify(x))` equals x; at initialisation each block is the identity and the network output is exactly zero; output shape (B, 1, 28, 28); attention matches a naive per-head implementation.
2. `model_report.py --model ddpm_dit_pixel --match-unet`: keep d = 256, heads = 4, p = 2 and choose N so that `|params_DiT − params_UNet| / params_UNet ≤ 0.10` (adjust d only if no N lands inside, and say so); candidates with parameter counts and GFLOPs go to `results/reference/dit_matching.json`; the chosen configuration becomes the default `DiTConfig`.
3. Train `ddpm_dit_pixel`, `train_seed = 0`, with the shared recipe (no separate tuning; if training diverges, report and ask).
4. Evaluate `ddpm_dit_pixel-ancestral1000-w2.0-s0`.
5. Extend the smoke test with a tiny DiT.

Acceptance: tests green; the match is within tolerance and recorded; DiT gives legible digits with TRTS ≥ 95 %; the row exists.

Stop: post the matching record and the DiT row next to the baseline row; ask "Phase 5 (axis D, DiT) is complete. Start Phase 6 (the full experiment matrix)?".

### Phase 6: Full experiment matrix

Goal: every cell of §6 for three training seeds; tables with mean ± std; guidance and step curves.

1. `scripts/run_matrix.py` over `matrix.py`: `--list`, `--dry-run` (checks which checkpoints, generated sets and cell JSONs exist, times one representative cell per family, prints the ETA per family and in total), `--run`, `--filter`, `--missing`. Tests: exactly 108 cells, unique ids, every id parses back into its fields.
2. Train the missing networks: `train_seed ∈ {1, 2}` for all four models. No further autoencoders: per §4.8 all three axis C seeds share `ae_s0`.
3. Dry run; write the ETA into the CHANGELOG; ask the author for the cost go-ahead (§2.4 item 2). If the ETA is unacceptable, the author trims `w_grid` for the ancestral families (for example to {1, 2, 3, 5}); the `w_main` cells are never trimmed.
4. `run_matrix.py --run`; it survives interruption and continues where it stopped when invoked again.
5. Final `scripts/aggregate.py`, reading only `results/cells/`, `results/train/` and `results/reference/`: `results/tables/main_table.{md,csv}` (rows: baseline ancestral1000, ddim50, euler50, latent ancestral1000, DiT ancestral1000 at `w_main`, plus the real-ceiling and real-vs-real rows; columns: TSTR, TRTS, FD, density, coverage, mem_rate as mean ± std over three seeds, then parameters, GFLOPs per image, NFE, training seconds, generation seconds per 10,000 images); `results/tables/all_cells.csv`; `figures/guidance_sweep.png` (subplots TSTR, TRTS, FD, density, coverage versus w, one line per configuration, error bars = std); `figures/steps.png` (TSTR and FD versus steps, DDIM against Euler at `w_main`). Captions carry the caveat of §4.7 item 3.
6. `sample.py --out figures/samples_{model}_w2.0.png` for the four models (seed 0).

Acceptance: `run_matrix.py --missing` prints nothing; one `aggregate.py` call regenerates all tables and both figures from scratch; the four grids exist; total GPU-hours in the CHANGELOG.

Stop: post the main table, the two figures and the GPU-hours; ask "Phase 6 (the full matrix) is complete. Start Phase 7 (consolidation)?".

### Phase 7: Consolidation and reproduction

Goal: a clean repository that reproduces every number from a fresh clone.

1. Gap check: `run_matrix.py --missing`; re-run anything missing; re-run any cell whose JSON lacks keys of §4.8 (fix the writer first, never hand-edit).
2. `scripts/reproduce.sh` with the stages `env` → `reference` (judge, `model_report` for both backbones, ceiling, sanity) → `ae` → `train` → `matrix` → `grids` → `aggregate`; `--dry-run` prints the stages and ETAs, `--from STAGE` resumes.
3. Cleanup: names as in §4.8, header comment in every file, dead code removed, docstrings that explain the rationale; `uv run pytest` green; `uv.lock` current.
4. README: purpose and design, environment (RTX 5070 and the cu128 note), commands, the main table, the two figures, the reproduction guide with the measured total time, the metric caveats, the list of what was not built (§8).
5. Local tag `v1.0`; CHANGELOG `audit` line (cells, seeds, GPU-hours, number of tests). No remote, no publication.

Acceptance: a fresh local clone passes `uv run pytest` including the smoke test; `reproduce.sh --dry-run` lists all stages with ETAs; every number in the README traces to a JSON under `results/`; every item of §9 holds.

Stop: post the §9 checklist with evidence for each item and wait; there is no next phase.

## 6. Experiment matrix (protocol constant)

| Family | Model | Sampler / steps | w | Training seeds | Cells |
|---|---|---|---|---|---|
| Baseline | `ddpm_unet_pixel` | ancestral 1000 | `w_grid` (6) | 0, 1, 2 | 18 |
| Axis A | `ddpm_unet_pixel` | ddim 50 | `w_grid` (6) | 0, 1, 2 | 18 |
| Axis A, steps | `ddpm_unet_pixel` | ddim 10, 20, 100 | `w_main` | 0, 1, 2 | 9 |
| Axis B | `fm_unet_pixel` | euler 50 | `w_grid` (6) | 0, 1, 2 | 18 |
| Axis B, steps | `fm_unet_pixel` | euler 10, 20, 100 | `w_main` | 0, 1, 2 | 9 |
| Axis C | `ddpm_unet_latent` | ancestral 1000 | `w_grid` (6) | 0, 1, 2 | 18 |
| Axis D | `ddpm_dit_pixel` | ancestral 1000 | `w_grid` (6) | 0, 1, 2 | 18 |

108 cells, each one 10,000-image generated set plus the full evaluation. Trained networks: 12 diffusion networks, 1 autoencoder (`ae_s0`, shared by all three axis C seeds per §4.8), 1 judge.

Cost, measured in the dry run: cell seconds ≈ (10,000 / generation batch) × steps × (2 if w ≠ 1 else 1) × t_fwd(batch) + t_eval, with t_eval about one to two minutes on the RTX 5070. The U-Net forward is about 2.7 GFLOPs per image, so the ancestral cells of the pixel U-Net and of DiT dominate (tens of minutes each); latent cells are far cheaper; DDIM and Euler cells take a minute or two. Expect one to two days of GPU time for the whole matrix. Training: 12 networks at the shared budget, roughly 10–20 minutes each for the U-Net, comparable or somewhat more for DiT.

## 7. Paper to implementation map

| Paper | Contribution here | Where |
|---|---|---|
| Auto-Encoding Variational Bayes | KL-regularised latent, reparameterisation | `nn/autoencoder.py` |
| Generative Adversarial Nets | Background only: adversarial training and its instability | reading only |
| Deep Unsupervised Learning using Nonequilibrium Thermodynamics | Forward and reverse Markov chains | `diffusion/schedule.py` |
| U-Net | Encoder–decoder with skip connections | `nn/unet.py`, `nn/blocks.py` |
| Denoising Diffusion Probabilistic Models | ε-prediction, linear schedule, ancestral sampling | `diffusion/ddpm.py`, baseline |
| Denoising Diffusion Implicit Models | Deterministic sampler, fewer steps | `diffusion/ddim.py` (axis A) |
| Classifier-Free Diffusion Guidance | Label dropping, guided combination, w sweep | `diffusion/cfg.py`, `training.py` |
| High-Resolution Image Synthesis with Latent Diffusion Models | Two stages, scale factor | `nn/autoencoder.py`, `diffusion/latent.py` (axis C) |
| Flow Matching for Generative Modeling | Linear path, velocity regression, ODE sampling | `diffusion/flow.py` (axis B) |
| Scalable Diffusion Models with Transformers | Patchify, adaLN-Zero, FLOPs as scale | `nn/dit.py`, `eval/efficiency.py` (axis D) |
| How good is my GAN? | TSTR and TRTS | `eval/classifier_metrics.py` |
| Reliable Fidelity and Diversity Metrics for Generative Models | Density and coverage | `eval/feature_metrics.py` |
| The Role of ImageNet Classes in Fréchet Inception Distance | Feature-space bias; MNIST-trained encoder and the caption caveat | `eval/feature_metrics.py` |
| Exposing flaws of generative model evaluation metrics and their unfair treatment of diffusion models | Extractor choice; memorisation check | `eval/memorization.py` |

## 8. Out of scope (not built without the author's approval)

- Any two-variable combination (DiT in latent space, Flow Matching with DiT, the SD3-like integration).
- GAN training; a standalone VAE generator; learned variance; other noise schedules; higher-order ODE solvers; DDIM with η > 0 in the protocol (the parameter exists for the identity test only).
- Perceptual or adversarial autoencoder losses; VQ latents.
- Inception FID, DINO or CLIP features, any pretrained network; other datasets or resolutions.
- Per-model hyper-parameter tuning; mixed-precision training or sampling.
- Metrics, figures, scripts or documents beyond those named in §4.7, §5 and §3.2.
- Publication: no remote, licence or release until the author asks.

## 9. Definition of done

1. Five implementations exist and are exercised by the tests and the matrix: the baseline DDPM and axes A, B, C, D, each changing exactly one variable relative to its comparison target.
2. The shared modules are used by all models: one guidance implementation, one training loop, one evaluation entry point.
3. The evaluation implements TSTR with the real ceiling, TRTS, FD and PRDC in an independently trained feature space, the memorisation check, and efficiency (parameters, FLOPs, training time, generation time); every metric has a test with a known expected outcome.
4. All 108 cells of §6 have JSON results with complete metadata; the main table reports mean ± std over three seeds at the same training budget and guidance weight; the guidance-sweep and step figures exist.
5. Every number in the README and the tables traces to a JSON, and `aggregate.py` regenerates all of them.
6. `reproduce.sh` reproduces everything from a fresh local clone; `pytest` including the smoke test passes on CPU.
7. The repository follows §2 and contains nothing from §8.
