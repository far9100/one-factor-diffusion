# Figures and Records (addendum to plan.md)

This addendum specifies and authorises every record, figure and viewing page of the project. It is part of the plan: for records, figures and their placement it takes precedence over plan.md §3.2, §3.3, §4.7 item 4, §4.8 and Phase 6 tasks 5–6; everything else in plan.md stands. Add one line to plan.md §0: "figures.md is part of the plan; it governs records, figures and the viewing page."

plan.md §8 still applies. Nothing beyond this catalogue is produced. No new metric is introduced: every figure re-presents numbers or images the pipeline already produces, or is a by-product of sampling with a fixed noise. Nothing is published; the viewing page is a local file.

## 0. Rules

1. Two producers, strictly separated. `scripts/aggregate.py` reads only `results/` and writes the tables, the F-series figures and `figures/index.html`; it never loads a checkpoint or a generated set. `scripts/figures.py` writes the V-series figures from checkpoints, generated sets, the autoencoder and the cell JSONs under `results/cells/` (V11 needs `trts.errors`, V12 needs `memorization.nearest`, V2 needs the list of cells); it computes no metric. The invariant is the direction of the dependency, not the file list: no number in a table comes from anything but `results/`, and no image comes from anything but a stored generated set or a checkpoint. `reproduce.sh` gets a `figures` stage between `matrix` and `aggregate`, replacing `grids`.
2. Every figure has the fixed file name of the catalogue and a caption written by the script from JSON metadata (model, sampler, steps, w, seed, and the visualisation sampler when it differs from the protocol sampler). Captions are Traditional Chinese prose (plan.md §2.2 item 2) and live in `figures/index.html` and in the figure's entry in `figures/figures_log.json`; a caption is never rendered into the PNG. matplotlib's default font carries no CJK glyph, and the only Chinese fonts on the reference machine are Windows system fonts, so a caption baked into a PNG would render as empty boxes or would stop reproducing on a fresh clone elsewhere, which breaks §9 item 6. Text inside a PNG is limited to short numeric or ASCII labels: `w=2.0`, `50 steps`, `t=900`, `epoch 10`, `3 to 5`. All figures live under `figures/` and are tracked.
3. Visualisation sampling uses DDIM-50 for ε-models (baseline, latent, DiT; DDIM applies to any ε-model) and Euler-50 for Flow Matching, unless the figure is about the sampler itself (V5, V6). Captions state the sampler. Figure-only noise is drawn once per figure from `sha("figure|{figure_id}")` (`utils.derive_seed`); the three pixel-space models share it; the latent model has a different tensor shape and draws its own from the same seed, and the caption says so.
4. Cost: one full regeneration of the V-series stays under 15 GPU-minutes. `figures.py` writes `figures/figures_log.json` (figure id, inputs, seed, wall-clock, caption).
5. Two tiers of image figure, because a caption and a class label cannot be drawn at 28 px:
   - Plain grids (V1, V2, V3, V7, V12) carry no text. They go through `utils.save_image_grid` at native 28-px resolution without upscaling.
   - Labelled figures (V4, V5, V6, V8, V9, V10, V11) are unreadable without a column or row label (the w value, the step count, t, the interpolation fraction and the block's sampler, the epoch, the requested and judged class). They are composed with matplotlib, `imshow(..., interpolation="nearest")` and integer upscaling only; the labels sit on the axes, never on the pixels. V8's latent channels keep the nearest upscaling it already specifies.

   `index.html` renders the first tier with `image-rendering: pixelated`. Tracked PNG under `figures/` stays below 40 MB.
6. `figures.py --smoke` produces every V figure whose inputs exist at the current phase — V7 needs four models, V8 the autoencoder, V9 training snapshots, so the set grows with the phases; `aggregate.py` on the smoke JSONs produces every F figure and the index. The smoke profile sets `snapshot_epochs = (1,)`, since it trains one epoch. Tests: after the smoke run every file the current phase promises exists, and every `src` and `href` in `index.html` resolves to an existing file.
7. Both scripts accept `--only ID` (regenerate one figure) and are idempotent. Idempotence needs an explicit exception to plan.md §2.4 item 3: that rule protects the results JSONs (`results/cells/`, `results/train/`, `results/reference/`), whose numbers must keep their provenance. Everything under `figures/` and `results/tables/`, `figures_log.json` and `index.html` included, is derived and is written with `write_json(..., overwrite=True)` or its equivalent.
8. Tracked artifacts. plan.md §3.3 tracks `results/**/*.json`, `results/tables/*` and `figures/**/*.png`; `figures/index.html` and `figures/figures_log.json` match none of those patterns. Both are added to the tracked list.

## 1. Records added to the schemas

Cell JSON (`results/cells/{cell_id}.json`), in addition to plan.md §4.8:

- `generation`: `clip_fraction` (fraction of pre-clamp output values outside [-1, 1]), `max_abs` (largest pre-clamp absolute value), `nonfinite_count` (non-finite values before quantisation), `peak_vram_bytes` (`torch.cuda.max_memory_allocated()` over the generation, null on CPU), `generation_batch` (moved here from `metadata`). The three tensor statistics are computed in `generate.py` on the pre-clamp **pixel** tensor — after `to_pixels`, which for axis C is unscale and decode, and before `to_uint8` — accumulated over the generation batches, and written to the sidecar `generated/{cell_id}.json`. Because `generated/` is not tracked, `eval/report.py` copies the whole block into the cell JSON. Moving `generation_batch` also changes the shared `utils.metadata_block`, `utils.METADATA_KEYS` and the schema test that compares against them; it is a de-duplication, since the sidecar already writes the field at top level. JSONs written before the move keep an unused `generation_batch` until they are regenerated.
- `valid`: `true` unless `nonfinite_count > 0`. An invalid cell keeps its JSON and its metrics, but `aggregate.py` excludes it from every table and figure and lists it in `index.html` under "invalid cells"; `run_matrix.py --missing` lists invalid cells as well.
- `trts.confusion`: 10×10, rows = requested class, columns = judge prediction. `trts.errors`: up to 48 entries `[index, requested, predicted]` of generated images the judge misclassifies, in index order; 48 is what V11 draws.
- `memorization.hist`: counts over 64 fixed bins whose edges are defined once in `config.py`, **0 to 8** in [0, 1]-scale L2 units (values beyond the last edge fall into the last bin). Measured on real MNIST, test-to-train nearest-neighbour distances run from 0.83 to 8.20 with τ_mem at about 1.26: 64 bins over 0 to 16 would leave 35 of them permanently empty and would resolve the calibration region with about 5 bins, where 0 to 8 uses 55 of the 64 and doubles that resolution. Output that overflows the range is not digit-like at all (uniform noise sits near 15, a white image near 21) and is already caught by `valid`, `max_abs` and `min_dist`, so the last bin becomes a clean "this model draws noise" signal rather than a lost measurement. The edges are fixed once: changing them later invalidates comparison across cells.
- `memorization.nearest`: the 16 closest pairs `[gen_index, train_index, distance]`.
- `tstr.train_accuracy` already exists; `aggregate.py` derives `gap = train_accuracy − accuracy`.

Training JSON (`results/train/{model}_s{seed}.json`):

- `loss_curve`: mean loss per 100 optimiser steps (188 values for the full budget), `loss_curve_stride = 100`. Accumulated in memory during training, not read back from the per-step CSV, which is a diagnostic and is not tracked.
- `peak_vram_bytes` over training; `snapshot_epochs`: the epochs at which V9 grids were sampled, {1, 2, 5, 10, 20, 40} in the protocol, sampled at `w_main`. The hook must not change the run it observes: it draws from its own `torch.Generator`, saves and restores the global RNG state around itself, is excluded from `total_seconds`, and returns the model to `train()` afterwards. Without those three, §4.5's "data order, initialisation, timestep draws, noise and label dropping all derive from the training seed" fails silently, the three seeds stop being comparable, and a network can no longer be reproduced from its seed.

`results/reference/metric_sanity.json`:

- `null_hist`: the test-to-train nearest-neighbour distances of the half of the test set on which the null rate is **measured** (§4.7 item 4 calibrates τ_mem on one half and measures on the other), over the same 64 bins, so that the histogram and the reported null rate describe the same images.
- `fd_floor`: FD between disjoint real test subsets of n ∈ {500, 1000, 2000, 5000} images, mean over 3 seeded draws. It is the same FD function applied to real data, a reference value, not a metric.

Tests: `clip_fraction` and `max_abs` on a synthetic tensor with known out-of-range entries equal the known values; `nonfinite_count` catches an injected NaN and sets `valid = false`; `loss_curve` has 188 entries for the full budget and the right count under `--smoke`; the snapshot hook leaves the training trajectory unchanged (same seed, snapshots on and off, same final loss); `memorization.hist` sums to the number of generated images.

## 2. Figure catalogue

### 2.1 F-series: from JSON only (`aggregate.py`)

| Id | File | Content | First available |
|---|---|---|---|
| F1 | `guidance_sweep.png` | Six panels versus w: TSTR, TRTS, FD, density, coverage, generalisation gap (`train_accuracy − TSTR`). One line per main configuration (baseline ancestral1000, ddim50, euler50, latent ancestral1000, DiT ancestral1000); error bars = std over training seeds; real ceiling and judge references as horizontal lines where they apply. | Phase 2 (partial); Phase 6 (full) |
| F2 | `steps.png` | Three panels versus steps (log x): TSTR, FD, generation seconds per image. DDIM on the baseline weights and Euler on the Flow-Matching weights at `w_main`; ancestral-1000 as a horizontal reference in the first two panels. | Phase 2 (DDIM); Phase 4 (Euler) |
| F3 | `quality_vs_compute.png` | Two panels: TSTR and FD versus GFLOPs per image (log x), one point per configuration at `w_main` (main configurations and the step variants), marker by model, label = sampler and steps; real ceiling as a horizontal line. Answers which technique buys the most quality per unit of compute. | Phase 2 |
| F4 | `confusion.png` | Two rows × five columns. Row 1: TSTR confusion matrices (seed 0, `w_main`) of the five main configurations, rows normalised, cells ≥ 1 % annotated. Row 2: TRTS confusion matrices (requested class versus judge prediction). Shows which digits a generator draws badly and which it draws as another digit. | Phase 2 (baseline, DDIM); Phase 6 (all) |
| F5 | `per_class.png` | Two panels (TSTR, TRTS): grouped bars per class for the five main configurations, mean over seeds; the per-class real ceiling and judge accuracy as markers. | Phase 2 |
| F6 | `loss_curves.png` | Four panels, one per model, `loss_curve` of every seed. Caption: ε-MSE and velocity-MSE have different scales; compare convergence shape within a panel, never levels across panels. | Phase 6 |
| F7 | `memorization_hist.png` | Five panels (main configurations, seed 0): histogram of generated-to-train nearest-neighbour distances over the null histogram (test-to-train), τ_mem marked, `mem_rate` in the title. The rate alone cannot show whether a shift is a few near-copies or a whole-distribution drift; the histogram can. | Phase 2 |
| F8 | `fd_floor.png` | FD real-versus-real as a function of n (from `fd_floor`), with the five main configurations' FD as horizontal lines. The curve must carry the n = 10,000 operating point as well, taken from the real-vs-real row of `real_ceiling.json`: the cells compare 10,000 generated against 10,000 real, and §4.7 item 3 names that row as the reported floor, the 5,000 row of `--sanity` having about twice the bias. The caption notes that the 10,000 point is a train subset against the test set while the rest are test against test. Shows how much of an FD difference lies above the finite-sample floor. | Phase 2 |

Per-class PRDC values (`prdc.per_class`) are shown as a table in `index.html`, not as a figure.

### 2.2 V-series: from checkpoints and generated sets (`figures.py`)

| Id | File | Content | GPU | First available |
|---|---|---|---|---|
| V1 | `samples_{model}_w2.0.png` | 10 classes × 8 images taken from the stored generated set of the main cell (seed 0). Four files. | none | Phase 2 (baseline), then per axis |
| V2 | `cells/{cell_id}.png` | 10 classes × 6 images from every cell's stored set. 108 files, the complete visual record of the matrix; linked from the cell browser. | none | Phase 2 onward, all in Phase 6 |
| V3 | `real_vs_generated.png` | Ten columns (classes); blocks of four rows: real test images, then each model's main cell (seed 0). All from stored sets. | none | Phase 2 (real + baseline), then per axis |
| V4 | `guidance_visual_{model}.png` | Ten rows (one fixed x_T per class) × seven columns, w ∈ {0, 1, 1.5, 2, 3, 5, 8}, same noise across columns. Shows what guidance does to an image; w = 0 is the unconditional branch. Four files. | about 1 min total | Phase 1F (baseline), then per axis |
| V5 | `steps_visual.png` | Same x_T; rows: five classes for DDIM on the baseline and the same five for Euler on Flow Matching; columns: 10, 20, 50, 100 steps. Shows how a deterministic trajectory converges with the step count and how the two objectives differ at matched steps. The caption states that the shared tensor is x_T for DDIM and x_0 for Euler: the same Gaussian draw, at opposite ends of the path. | under 30 s | Phase 2 (DDIM rows); Phase 4 (Euler rows) |
| V6 | `trajectory_{model}.png` | Ten rows (classes); columns: snapshots along one run of the protocol sampler. Baseline and DiT: ancestral-1000 at t = 999, 900, …, 100, 0. Latent: ancestral-1000 in latent space, each snapshot decoded. Flow Matching: Euler-100 at t = 0, 0.1, …, 1. Four files. | about 1 min total | Phase 1F (baseline), then per axis |
| V7 | `same_noise_models.png` | Columns: baseline, Flow Matching, DiT (shared x_T) and latent (own noise, stated in the caption); rows: 10 classes × 2 samples. The single-variable design as one picture. | under 30 s | Phase 5 |
| V8 | `ae_reconstruction.png` | Ten rows (one test image per class); columns: original, reconstruction, absolute error (shared scale), and the four latent channels (7×7, nearest upscaling, per-channel min–max). | none | Phase 3 |
| V9 | `training_progress_{model}.png` | Columns = `snapshot_epochs` {1, 2, 5, 10, 20, 40}; each column a 10 × 4 grid sampled during training at `w_main` with the figure noise and the visualisation sampler. Grids are written by `training.py` to `samples/{model}_s{seed}/epoch_{e}.png` (ignored); `figures.py` composes the lowest seed that has snapshots. The caption states the seed. Four files. | seconds per snapshot | Phase 6 |
| V10 | `interpolation.png` | Spherical interpolation between two x_T, eight columns, five class rows, DDIM-50 on the baseline; a second block with the same endpoints through Euler-50 on Flow Matching. Illustrates that a deterministic sampler maps noise to images continuously. | about 10 s | Phase 1F (baseline block); Phase 4 (Flow block) |
| V11 | `failure_gallery_{model}.png` | Up to 48 images of the main cell that the judge misclassifies (`trts.errors`), each titled with the requested and the judged class; all of them if fewer; a one-line image stating that there were no judge errors if none. Four files. | none | Phase 2 (baseline), then per axis |
| V12 | `memorization/{cell_id}.png` | The 16 closest (generated, training) pairs of every `w_main`, seed-0 cell, drawn from `memorization.nearest` and the stored sets. Eleven files. Produced here, not by `evaluate.py`, which only records the indices. | none | Phase 2 onward |

### 2.3 `figures/index.html` (`aggregate.py`)

One local page, relative paths only, no external resources, no JavaScript needed, inline CSS only. Prose is Traditional Chinese; the page carries every figure caption, since the PNGs do not (rule 2). Sections in order: header (git commit, generation timestamp, number of valid and invalid cells); main table; F figures with captions; V figures grouped by axis (baseline, A, B, C, D) with captions; cell browser (one row per cell: the `all_cells.csv` columns, validity, a link to its V2 thumbnail and, for main cells, links to V11 and V12); reference numbers (judge, real ceiling, metric sanity including `fd_floor`); per-class PRDC table for the main configurations. Opened with a browser from the local file system.

## 3. Placement in the phases

Phase 1F, inserted between Phase 1 and Phase 2, ends with a stop gate like every phase. It carries only the records whose producers exist by the end of it; the rest of §1 moves to Phase 2, where its producers are built.

1. `diffusion/ddim.py`, moved here from Phase 2 task 1 with its tests. Rule 3 makes DDIM-50 the visualisation sampler of every ε-model, and V10 cannot fall back to a stochastic sampler, so V4 and V10 both need it. `scripts/sample.py` gains `ddim` in `SAMPLERS`.
2. The schema additions of §1 whose producers exist: the `generation` block in `generate.py`, `loss_curve`, `peak_vram_bytes` and the `snapshot_epochs` hook in `training.py`, and the new constants in `config.py` (histogram bins, `snapshot_epochs`, the visualisation sampler and w). The clip statistics already exist as `scripts/sample.py`'s print-only diagnostic and move into a shared helper rather than being written a second time.
3. `scripts/figures.py`: a registry of the catalogue (figure id → producer, required inputs), `--only`, `--smoke`, the log; producers for V4, V6 and V10 (baseline block), which need `checkpoints/ddpm_unet_pixel_s0.pt` and the DDIM sampler of task 1.
4. `aggregate.py`: `index.html` skeleton that lists whatever exists.
5. Retrain `ddpm_unet_pixel_s0`, which predates the snapshot hook, so that all twelve networks carry the same fields. Its results JSON and its per-step CSV are deleted first in a commit that says why: `training.py` appends to the CSV and writes a header only when the file is absent, so retraining over the old file would leave one 37,440-row mixture of two runs.

Acceptance: tests green; V4, V6 and V10 exist for the baseline and are legible; the smoke run produces them from the smoke checkpoint. Stop: post the three figures and ask "Phase 1F is complete. Start Phase 2?".

Phase 2 carries the rest of §1 — `valid`, `trts.confusion`, `trts.errors`, `memorization.hist` and `memorization.nearest` in `eval/report.py` and `eval/memorization.py`, `null_hist` and `fd_floor` in `scripts/reference.py --sanity`, with the tests of §1 — because none of those files exists before Phase 2. It adds V1 (baseline), V2 for every evaluated cell, V3 (real and baseline blocks), V5 (DDIM rows), V11 (baseline), V12, and F1–F5, F7, F8 for the cells that exist; the index gains its sections.
Phase 3 adds V8, and V1–V4, V6, V11 for the latent model.
Phase 4 adds the Euler rows of V5, the Flow block of V10, the Euler line of F2, and V1–V4, V6, V11 for Flow Matching.
Phase 5 adds V7 and V1–V4, V6, V11 for DiT.
Phase 6 regenerates everything over the full matrix and adds V9 and F6.
Phase 7: the `figures` stage of `reproduce.sh`; the README links `figures/index.html` (opened locally) and keeps the main table, F1 and F2 inline.

Every phase summary at a stop gate includes the figures that phase produced.

## 4. Decisions on the proposal of the display review

Adopted as proposed: `clip_fraction`, `max_abs`, `nonfinite_count`, `peak_vram_bytes`, the down-sampled `loss_curve`; confusion matrices; per-class bars; quality versus compute; loss curves; the guidance visual sweep; the steps visual sweep; real versus generated; the denoising trajectory; the autoencoder reconstruction; the local index page; the quick look through `sample.py` until Phase 2 exists.

Adopted with changes: the four-model same-noise figure shares noise among the three pixel-space models only (the latent model cannot); all visual figures are produced by `figures.py`, never by `aggregate.py`, so that `aggregate.py` stays reproducible from `results/` alone; the memorisation pair figure moves from `evaluate.py` to `figures.py`; the `valid` flag and the exclusion rule are added so that a diverged cell cannot enter a table as an ordinary number.

Added beyond the proposal: V2 per-cell thumbnails (the complete visual record), V9 training progress, V10 interpolation, V11 failure gallery, F7 memorisation histograms, F8 FD floor, `trts.confusion`, the generalisation-gap panel of F1, the seconds-per-image panel of F2, the w = 0 column of V4.

Not adopted: an `epoch_seconds` figure (recorded only; `aggregate.py` prints a warning when the maximum epoch time exceeds 1.3 × the median); a per-class PRDC figure (table in the index instead); the per-step loss CSV in version control; any online page; any new metric.

Corrected after checking this addendum against the repository. Four by the author's decision: `diffusion/ddim.py` moves into Phase 1F, since V4 and V10 cannot be drawn without it; the memorisation histogram runs 0 to 8, not 0 to 16, on the measured range of real nearest-neighbour distances; captions are Traditional Chinese and live in `index.html`, never in the PNG, because matplotlib's default font has no CJK glyph; `ddpm_unet_pixel_s0` is retrained so that all twelve networks carry the same training fields. Then: rule 1 states the dependency invariant rather than a file list, because `figures.py` does read `results/cells/` for V2, V11 and V12; rule 5 splits into plain grids and labelled figures, because a label cannot be drawn at 28 px and six of the twelve V figures need one; rule 6 becomes phase-relative; rule 7 records the overwrite exception that idempotence needs; rule 8 adds the two non-PNG artifacts to the tracked list; the rest of §1 moves to Phase 2 with its producers; F8 gains the n = 10,000 operating point; `null_hist` names which half of the test set it uses; the snapshot hook gets the three constraints that keep training reproducible; `trts.errors` caps at 48 to match V11; V9 states its w.

## 5. Acceptance of this addendum as a whole

1. One `aggregate.py` call regenerates every table, every F figure and `index.html` from `results/` alone; one `figures.py` call regenerates every V figure from checkpoints, generated sets and the cell JSONs; both are recorded in the CHANGELOG with their wall-clock.
2. Every number in every figure traces to a JSON under `results/`; every image in a V figure traces to a stored generated set, or to a checkpoint plus the figure seed recorded in `figures_log.json`.
3. After the smoke run the catalogue is complete for the current phase and every link in `index.html` resolves.
4. Tracked PNG under `figures/` below 40 MB; a full V-series regeneration below 15 GPU-minutes.
