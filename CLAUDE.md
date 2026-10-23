# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Skin-lesion segmentation research built on **TransUNet** (R50+ViT-B_16). Models train on **ISIC 2017** and are evaluated cross-domain on **PH2**. The work is a three-phase pipeline; each phase consumes the previous phase's checkpoint:

- **Phase 1** (`train_transunet.py`) — vanilla TransUNet, segmentation only. Loss = `0.5*CE + 0.5*Dice`, SGD + poly LR, ImageNet-pretrained ViT. Produces the stage-1 checkpoint.
- **Phase 2** (`train_transunet_phase2.py` → `engine.py`) — a multi-task ("MT-like") extension that adds a CLS head, a dual-task distance-transform (SDF) head, a deep-supervision head, and attention-consistency losses, trained semi-supervised. Initialized from phase 1 via `--stage1_pth`.
- **Phase 3** (`adapt/test_tta.py`) — test-time adaptation (TTA) of the phase-2 model on PH2. Adapters: `tent`, `eata`, `sar`, `cotta`, plus `noadapt_phase1` / `noadapt_phase2` baselines.

Shared across phases: `dataset.py` (data), `utils/validate.py` (eval), `utils/runtime.py` (cls labels + resize). The original upstream TransUNet code lives under `model/` (`model/train.py`, `model/trainer.py`, `model/test.py`, `model/README.md`) and is **not** the active training path — the repo's own root scripts are.

## Commands

All commands run from the repo root, typically single-GPU (`CUDA_VISIBLE_DEVICES=0`). **CUDA is required** — models are built directly on `.cuda()`. Reference invocations live in `script/` (`trainTrUnet.sh`, `train_phase2.sh`, `phase3_baseline.sh`). There is **no test suite, linter, or build step** — this is a script-driven research codebase.

```bash
# Phase 1: train TransUNet on ISIC  (checkpoints → history/<exp_name>/)
CUDA_VISIBLE_DEVICES=0 python train_transunet.py --exp_name transunet_isic_stage1

# Phase 1: evaluate a checkpoint on PH2 (3-scale + flip/rot TTA)
CUDA_VISIBLE_DEVICES=0 python test_transunet.py \
  --checkpoint history/transunet_isic_stage1/last_epoch_101.pth

# Phase 2: multi-task fine-tune from the phase-1 checkpoint
CUDA_VISIBLE_DEVICES=0 python train_transunet_phase2.py \
  --exp_name tu_phase2_fgratio_blindCLS --data isic \
  --stage1_pth history/transunet_isic_stage1/last_epoch_101.pth \
  --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold 0.5 \
  --train_mode_params full --cls_attention_mode cls_reads_patches --epoch 20

# Phase 3: test-time adaptation on PH2 (swap --adapter for tent/eata/sar/cotta)
CUDA_VISIBLE_DEVICES=0 python adapt/test_tta.py \
  --exp_name exp_phase3 --adapter tent --data ph2 --ph2_test \
  --pretrain history/<month>_<day>/<phase2_exp>/last_epoch_20.pth \
  --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold 0.5 \
  --tta_steps 5 --trainable_affine_layers ln gn \
  --lambda_att 0 --lambda_corr 0 --lambda_dual 0   # disable proposal losses for a Tent baseline
```

## Architecture — the non-obvious parts

### Two separate network definitions
- `model/networks/vit_seg_modeling.py` — stock TransUNet, single seg output. Used by **phase 1** and `test_transunet.py`.
- `model/networks/vit_seg_modeling_mt_ext.py` — the multi-task variant. `VisionTransformer.forward(x, cls_attention_mode=..., return_coarse=False)` returns a **5-tuple**: `(mask_logits, dt_logits, cls_logits, attn_weights, ds_mask_logits)`. **All of `engine.py`, `utils/validate.py`, and every TTA adapter depend on this exact tuple shape.** A learnable `cls_token` is prepended (token 0); `head` (Linear→2) reads it for classification, `deep_supervision_segmentation_head` reads the patch tokens at transformer resolution, `dual_task_segmentation_head` (1 channel, `tanh`) predicts a signed distance map. With `return_coarse=True` (only Phase-2's `engine.py` passes this) it appends a 6th element `coarse_logits` (B,2,8,8) from `coarse_head` (an MLP on the CLS token) — the default call is unchanged so validate/adapters keep the 5-tuple.

### `cls_attention_mode` ("blindCLS" vs "seeCLS")
In the attention block (`vit_seg_modeling_mt_ext.py` ~line 84): `cls_reads_patches` sets the CLS-key column for patch queries to `-inf` so **patches cannot attend to the CLS token but CLS can still read patches** (one-directional). `full` is standard bidirectional attention. This is the core knob behind the `blindCLS`/`seeCLS` experiments.

### Model construction is an import side effect
`model/train_phase2.py` builds the phase-2 `net` **at import time** via `from __main__ import args`. Therefore argparse **must be parsed in `__main__` before importing `model.train_phase2`** — see the ordering in `train_transunet_phase2.py` and `adapt/test_tta.py` (it imports the model only after `args` exists). Phase 1 instead calls `train_transunet.build_model(args)` and uses a `sys.path` insert of `model/` plus `importlib` to load `model/utils.py` as `transunet_model_utils`, avoiding a clash with the repo's own `utils/` package.

### Shape-tolerant checkpoint loading (intentional)
`engine.load_stage1_checkpoint`, `test_transunet.load_checkpoint`, and `adapt/test_tta.load_checkpoint` all strip a `module.` prefix and load with `strict=False`, keeping only keys whose shapes match. This lets a single-head phase-1 checkpoint initialize the multi-head phase-2 model (new heads are skipped, reported as "skipped/missing tensors").

### Semi-supervised batching (phase 2)
`dataset.get_data` for ISIC concatenates a labeled and an unlabeled copy of train+test images and draws batches with `TwoStreamBatchSampler` (`utils/sampler.py`) so **each batch is half labeled / half unlabeled**. In `engine.py`, `supervised_bs = batch_size // 2`; supervised losses (CE/label-smooth CE, dice, SDF MSE, deep supervision) use only the first half, while the consistency loss spans the whole batch. Consistency weight ramps up via a sigmoid over 40 epochs (`utils/learning_rate.get_current_consistency_weight`).

### Loss & training-scope flags (phase 2, all in `engine.trainer`)
- `--train_mode` selects which **losses** are active: `seg_only`, `cls_only`, `seg+cls`, `seg+dual`, `seg+cls+dual`. `--cls_late` delays adding the CLS loss until `iter_num > cls_late`.
- `--train_mode_params` (`engine.set_trainable_params`) selects which **parameters** are trainable, by name prefix — combinable: `new_heads`, `full`, `encoder`, `decoder`, `seg_head`, `cls_head`, `dual_head`, `ds_head`, `affine` (the last unfreezes all norm-layer weight/bias).
- Extra optional aux-loss weights: `--att_loss`, `--cs_loss`, `--ac_loss`, `--ds` (attention, cls-seg consistency, activation consistency, deep supervision). NaN-loss iterations are skipped.
- Optimizer is `adam`/`adamw` only (`utils/optimizer.get_optim`); LR is poly-decayed with a `5e-6` floor (`utils/learning_rate.adjust_learning_rate`).

### Classification labels are configurable (`utils/runtime.py`, `utils/classification_labels.py`)
`--cls_label_source ∈ {origin, heuristic, none, coarse_mask}`. `heuristic` derives the binary label from the **segmentation mask** via `--cls_heuristic` (`fg_ratio` = foreground area fraction, `bbox_ratio` = bbox area fraction) thresholded by `--cls_heuristic_threshold`. `origin` reads ISIC Part3 CSVs / the PH2 `.txt`. `none` disables the CLS loss (zeros). Labels flow as a `name → 0/1` dict (`get_cls_label` → `name_list_to_cls_label`). **`coarse_mask`** is a spatial pseudo-label: instead of a scalar per image, the target is the GT mask **downsampled to 8×8** (cell = 1 if ≥50% foreground), computed on the fly in `engine.trainer` from the batch masks (so `get_cls_label` returns `{}`). It's predicted by `coarse_head` off the CLS token and trained with CE (`ce_loss(coarse_logits[:supervised_bs], coarse_gt)`), reusing the `--cls_weight` knob in place of the binary CLS loss. Validate/parse treat `coarse_mask` like `none` for the (unused) binary-CLS metric.

### TTA adapters (`adapt/`)
Each adapter module exposes `setup_tta(model, ...)`; `adapt/test_tta.get_adapter_setup` dispatches by name. All five share the same proposal-loss vocabulary, weighted by `--lambda_{mask,cls,att,corr,dual}` (set any to `0` to disable):
- **tent** (`adapter.py`) — entropy minimization (mask + cls + attention + correlation + dual), updates only selected affine norm params.
- **eata** (`eata_adapter.py`) — adds EATA sample selection (reliability by cls entropy `< e_margin`, redundancy by cosine distance to a moving-average prob) and optional Fisher/EWC regularization.
- **sar** (`sar_adapter.py`) — reliable-entropy minimization with a **SAM optimizer** (two forward/backward passes per step: perturb then update).
- **cotta** (`cotta_adapter.py`) — EMA teacher + augmentation-averaged pseudo-labels (used when anchor confidence `< ap`), symmetric soft-CE distillation, and **stochastic weight restore** (`rst_m`). By default adapts **all** params, not just norms.

`--trainable_affine_layers` chooses which norm types adapt (`bn`/`ln`/`gn`, or `all`/`full` for everything). TTA forward runs inside `torch.no_grad()` in `utils/validate.py`, but each adapter's `forward_and_adapt` is wrapped in `@torch.enable_grad()` to re-enable gradients; state resets use `torch.inference_mode()`. The adapters' `_split_segmentation_branches` helpers also handle a 4-channel two-head variant, but this repo's model is single-head (2-channel).

### Evaluation (`utils/validate.py`)
Test datasets yield **three scales** per sample (`224, 256, 288`; see `MyTestDataSet_seg` / `MyTestPH2DataSet_seg` returning `image0/1/2`). `val_mode_seg_multi_scale[_transunet]` runs each scale through a **6-view flip/rotation TTA** (`_augmented_predict*`), sums logits, then thresholds. Reports per-image Dice/Jaccard/sensitivity/specificity/accuracy plus classification metrics (`cla_evaluate` in `utils/metrics.py`). `val_mode_seg` is the lighter single-scale validation used during training. Predictions/GT/overlays are written to `<exp>/image/`.

## Preparation phase (shape-aware source training) — proposed direction

A fourth, standalone training stage (`train_prep.py`; model in `model/networks/prep_transunet.py`) that strengthens cross-domain generalization *before* any test-time adaptation. It retains the original TransUNet segmentation head and objective (`0.5*CE + 0.5*Dice`) and adds three auxiliary components that require **no target-domain labels**:

- **Signed-distance (SDF) branch + dual-task consistency.** An SDF head regresses the normalized signed-distance map of the target structure, and a consistency term couples the SDF-derived foreground probability to the softmax segmentation, encouraging boundary-aware, geometrically coherent masks (the same dual-task formulation as Phase 2).
- **Global Descriptor Module (GDM)** (`model/networks/global_descriptor_module.py`; ground-truth extraction in `utils/global_descriptors.py`). From the encoder bottleneck — and *independently of the decoder / segmentation output* — it regresses image-normalized global shape statistics of the target: foreground-area ratio, normalized centroid, second-order central spatial moments, and boundary-to-area ratio. Each descriptor is predicted **probabilistically** (a mean and a log-variance) and trained with a **heteroscedastic (aleatoric-uncertainty) regression loss**, so the network learns *per-descriptor confidence* and down-weights descriptors it cannot estimate reliably. Descriptors are computed directly from the masks; binary and multi-class targets are supported and each descriptor can be individually enabled or disabled.
- **Transformation-consistency** (`utils/transform_consistency.py`). Two augmentations of each image must yield *consistent* global predictions under the correct symmetry: **invariance** to appearance perturbations (brightness/contrast/gamma, additive noise, blur, Fourier-amplitude perturbation, and modality-appropriate stain/intensity perturbation) and **equivariance** to geometric transforms (flips, rotations, resize, crop), where the centroid and second-order moments are mapped by the analytic affine rule while the area-ratio and boundary-to-area descriptors remain invariant under area-preserving maps.

The composite objective (`utils/prep_losses.py`) is `L = L_seg + w_cons(t)·L_dual-consistency + λ_sdf·L_SDF + λ_g·L_global + λ_trans·L_transform`, with `w_cons(t)` a sigmoid ramp-up. The motivating hypothesis is that explicit, uncertainty-aware supervision of *global shape* — a largely domain-invariant property of anatomy — regularizes the encoder toward transferable representations and produces calibrated shape priors that can subsequently guide adaptation.

**Proposed research directions.**
1. *Initialization.* Warm-starting the preparation stage from a converged Phase-1 segmentation checkpoint (rather than ImageNet) is decisive: under matched initialization the shape-aware preparation matches or exceeds the multi-task no-adaptation baseline on most transfers, whereas ImageNet initialization under-trains within the same budget. Adopt Phase-1 warm-start as the canonical preparation initialization and study the interaction between source-convergence quality and auxiliary-task benefit.
2. *Optimization of the auxiliary heads.* The randomly-initialized probabilistic heads can destabilize a converged backbone (the heteroscedastic log-variance may diverge); gradient-norm clipping stabilizes them, and a two-speed fine-tuning schedule (low learning rate on the pretrained backbone, higher on the new heads) preserves source-converged features while the shape heads adapt.
3. *Modality-/uncertainty-adaptive weighting.* On high-noise modalities (e.g. ultrasound) the auxiliary objectives can compete with segmentation; weight `λ_g`/`λ_trans` (and per-descriptor terms) by modality or by the *learned descriptor uncertainties*, automatically discounting ill-posed descriptors.
4. *Descriptor and equivariance coverage.* Extend to higher-order and per-class descriptors and to multi-class SDF (per-class distance transform); broaden geometric equivariance beyond the dihedral group + resize/crop toward continuous affine transforms, with validity gating when foreground leaves the field of view under cropping.
5. *Coupling to test-time adaptation (central direction).* The calibrated descriptors and their uncertainties are *learned, per-image shape priors*: at test time, adapt by minimizing the confidence-weighted discrepancy between the model's segmentation-derived global descriptors and the GDM's predicted descriptors. This generalizes the fixed class-ratio prior of moment-based TTA (Bateson et al., MICCAI 2022) to a learned, multi-descriptor, uncertainty-aware prior — the natural bridge from preparation to Phase 3.
6. *Evaluation.* Report the preparation model as a *before-TTA* baseline, directly comparable to the multi-task no-adaptation model under the identical backbone and 3-scale/flip-rotation protocol, isolating shape-aware preparation from test-time adaptation.

## UNet track (ResNet50-UNet architecture comparison)

A parallel study runs a **pretrained ResNet50-UNet** (`model/networks/unet.py` — torchvision `resnet50` IMAGENET1K_V2 encoder + UNet decoder to full res, 2-class, 1→3ch input repeat) through the same three stages as the TransUNet pipeline. **Every UNet-track artifact lives under `history/UNET/`** (layout: phase-1 `history/UNET/<src>/`, no-adapt `noadapt_<src>_to_<tgt>/`, prep `prep_<src>/`, gated-GDA `ugda_<src>_<lrtag>/`). Source→target pairs: `isic→ph2`, `tn3k→ddti`, `shenzhen→montgomery`, `crag→glas`.

**Current best cross-domain Dice** (best per pair in **bold**):

| Source → Target | UNet phase1-noadapt | prep-UNet no-adapt | gated-GDA (batch-stat) |
|---|---|---|---|
| ISIC → PH2            | 0.9225 | **0.9291** | 0.8759 |
| TN3K → DDTI          | 0.6620 | 0.6559 | **0.7299** |
| Shenzhen → Montgomery | 0.8815 | 0.8991 | **0.9324** |
| CRAG → GlaS          | 0.6217 | 0.6442 | **0.7815** |

Prep helps 3/4 (largest on the hardest transfers). Gated-GDA adapts **BatchNorm** (UNet has no LN/GN): a large lever on hard transfers but it over-adapts near-saturated ISIC→PH2 (−0.053) via BN-*statistic* recalibration — `--gda_keep_bn_stats` keeps source BN running stats (affine still adapts by gradient) and restores ISIC→PH2 to **0.9295** (≈ no-adapt). Recipe is per-pair: batch-stat on high-gap transfers, keep-BN-stats on near-saturated.

**Exact configs** (runners in `script/run_unet_phase1.sh`, `run_prep_unet.sh`, `run_unet_noadapt.sh`, `run_gatedgda_unet.sh`; all single-GPU, `conda activate gs-transunet`):

```bash
# Phase 1 — seg-only (0.5*CE + 0.5*Dice, SGD poly lr 0.01, batch 16, 80 ep) -> history/UNET/<data>/
python train_unet.py --data isic --epoch 80 --batch_size 16 --num_workers 8

# Prep — shape-aware, warm-started from the phase-1 ckpt (AMP + grad-clip 10, 50 ep) -> history/UNET/prep_<data>/
python train_prep_unet.py --data isic --stage1_pth history/UNET/isic/last_epoch_80.pth \
  --epoch 50 --batch_size 16 --num_workers 8

# No-adapt cross-domain eval (3-scale + flip/rot TTA) -> history/UNET/noadapt_<src>_to_<tgt>/
python test_unet.py --checkpoint history/UNET/isic/last_epoch_80.pth --data ph2 \
  --exp_name UNET/noadapt_isic_to_ph2 --no_visualize

# Gated-GDA TTA on the prep-UNet ckpt (batch-stat default) -> history/UNET/ugda_<src>_<lrtag>/
python adapt/test_tta.py --exp_name UNET/ugda_isic_lr1e5 \
  --adapter gated_global_descriptor_adaptor --arch unet \
  --pretrain history/UNET/prep_isic/prep_last_50.pth --data ph2 --ggda_mode full \
  --tta_lr 1e-5 --tta_steps 5 --trainable_affine_layers bn \
  --gda_lambda_ent 1.0 --gda_lambda_corr 1.0 --gda_lambda_global 1.0 --gda_lambda_view 1.0 --gda_lambda_anchor 0.0 \
  --ggda_num_aug 4 --ggda_gate_skip_thresh 0.1 --no_visualize
#   add  --gda_keep_bn_stats   to freeze source BN running stats (fixes near-saturated pairs, e.g. ISIC→PH2 -> 0.9295)
```

Notes: `--arch {transunet,unet}` in `adapt/test_tta.py` selects the backbone (unet builds `PrepUNet` from `ResNet50UNet`). UNet gated-GDA uses `--trainable_affine_layers bn` (63 BN layers; no LN/GN). lr 1e-5 vs 1e-4 are identical here (the lever is BN stats, not gradients — confirmed by flat lr / skip-threshold / λ-grid sweeps). Phase-1 best source-val Dice: isic 0.866, tn3k 0.795, shenzhen 0.953, crag 0.886.

## Outputs & conventions

- **Phase 1 & TTA** write to `history/<exp_name>/`. **Phase 2** writes to `history/<month>_<day>/<exp_name>/` (date prefix from `utils/prepare.get_month_day()`), and on startup `utils/prepare.clean` handles a same-named folder and `backup` copies all `.py` files into `backup_pyfile/` (mirroring the source tree). These two output-path conventions differ — match the one the phase you're touching uses.
- `utils/prepare.clean` on a same-named folder: **interactive TTY** → prompts to delete; **non-interactive** (nohup/tmux pipe/cron) → warns and *reuses* the folder rather than raising `EOFError` at startup; `GSTU_OVERWRITE=1` → deletes without asking. Use the env var for unattended sweeps that intend to overwrite.
- Checkpoints: `best_model.pth` (best val Dice) and `last_epoch_N.pth`. Logs: `log.txt` / `tta_test_log.txt`. TensorBoard scalars (via `tensorboardX`) under the exp dir.
- ISIC loader tolerates both flat and nested (`Training_Data/...`) directory layouts.
- `.gitignore` keeps source, experiment runners, Markdown reports, figures and text experiment logs. All `.pth` checkpoints and `.npy` dictionaries in `history/` are tracked with Git LFS; datasets, caches, TensorBoard events and local agent/migration state remain untracked. See `REPOSITORY_CONTENTS.md` and `ALL_CHECKPOINTS.md`.

## Paths (`utils/paths.py`)

Dataset roots and pretrained-weight locations are resolved in **one place** instead of being hard-coded in each script's argparse block. Every `--*_root` and `--pretrained_npz` default now calls into it.

- `DATA_ROOT` ← `$GSTU_DATA_ROOT`, else the first existing of `/mnt/disk1/namnp`, `/mnt/disk4/namnp`. The tree below it is unchanged: `<root>/GSTransUNet/ISIC2017`, `<root>/Pathology/CRAG`, `<root>/MMWHS/npy`, …
- `vit_npz_path()` ← `$GSTU_VIT_NPZ`, else the first existing of `<repo>/pretrained/imagenet21k/R50+ViT-B_16.npz`, `<DATA_ROOT>/vit_checkpoint/...`. Only read under `--load_imagenet_pretrain` (TransUNet phase 1, prep-TransUNet); phases that warm-start from a checkpoint never touch it.
- Per-run overrides still work exactly as before (`--isic_root /some/path`), and take precedence.
- Moving the repo to a new machine = point `GSTU_DATA_ROOT` at the data. No source edits.

`python check_setup.py [dataset ...]` is the preflight: verifies packages, CUDA + per-GPU free memory, every dataset root and its expected subdirectories, and the pretrained weights. Exit 0 when clean. Run it before a session.

## Environment

The working env is **`gs-transunet`** (`/mnt/disk1/aiotlab/envs/gs-transunet`): Python 3.10.13, `torch==2.0.1` (cu118), `torchvision==0.15.2`, numpy 1.26, opencv 4.7, plus `medpy`, `SimpleITK`, `ml_collections`, `tensorboardX`, `h5py`, scikit-image/learn. `matplotlib` is **not** installed — only `figures/plot_*.py` need it (`pip install matplotlib` if you want the figures).

`model/requirements.txt` describes the original Python 3.7-era stack (`torch==1.4.0`) and is **not** what runs — the root scripts use `argparse.BooleanOptionalAction` (Python ≥3.9). Ignore it.

**CUDA is required** (models are built directly on `.cuda()`). Note this shell exports `CUDA_VISIBLE_DEVICES=1` by default; pass it explicitly per run.
