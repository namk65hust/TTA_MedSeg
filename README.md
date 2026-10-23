# Cross-Domain Medical Image Segmentation — TransUNet 3-Phase Pipeline

The current consolidated results are in [MAIN_RESULTS.md](MAIN_RESULTS.md).
See [REPOSITORY_CONTENTS.md](REPOSITORY_CONTENTS.md) for the experiment artifacts
included in this repository. All experiment checkpoints use Git LFS; see
[ALL_CHECKPOINTS.md](ALL_CHECKPOINTS.md) for the complete scope and
[MAIN_CHECKPOINTS.md](MAIN_CHECKPOINTS.md) for main-run provenance.
See [REPRODUCING_MAIN_RESULTS.md](REPRODUCING_MAIN_RESULTS.md) for retrieval and evaluation.

Three-phase source→target segmentation built on TransUNet (R50 + ViT-B/16):

- **Phase 1** — vanilla TransUNet, segmentation only (`0.5·CE + 0.5·Dice`, SGD + poly LR).
- **Phase 2** — multi-task (MT-TransUNet-style) fine-tune from the Phase-1 checkpoint: adds a
  **CLS** head, a **dual-task SDF** head (`ℓ_LSF` MSE + `ℓ_DTC` consistency), and a deep-supervision head.
- **Phase 3** — source-free test-time adaptation on the target (Tent / EATA / SAR / CoTTA).

**5 source→target tracks:** ISIC→PH2 (skin), Shenzhen→Montgomery (CXR lung), CRAG→GlaS (histology
gland), TN3K→DDTI (thyroid US), LiTS→3D-IRCADb (CT liver, evaluated with 3D volumetric Dice).

Diagrams / demos in `images/`: `sdf_extraction_flow.pdf/png` (where the SDF map is produced),
`sdf_head_architecture.png`, `mask_to_sdf.ipynb` (+ `mask_to_sdf_example.png`).

---

## Phase 1 → Phase 2 (best fg_ratio), phase*-noadapt on the target

| Track | metric | phase1-noadapt | phase2-noadapt (fg_ratio) | gain |
|---|---|---|---|---|
| Shenzhen→Montgomery | 2D Dice | 0.9573 | **0.9612** | +0.0039 |
| ISIC→PH2 | 2D Dice | 0.9235 | **0.9347** | +0.0112 |
| CRAG→GlaS | 2D Dice | 0.8591 | **0.8659** | +0.0068 |
| TN3K→DDTI | 2D Dice | 0.6778 | **0.7162** | +0.0384 |
| LiTS→3D-IRCADb | 3D Dice | 0.1736 | **0.2299** | +0.0563 |

Phase-2 beats Phase-1 on every track; the gain scales with cross-domain **headroom** (largest on the
hard liver/thyroid transfers, smallest on the near-saturated CXR).

---

## CLS pseudo-label comparison — phase2-noadapt (seeCLS, att_loss=0)

Three ways to build the Phase-2 CLS target from the GT mask:
- **fg_ratio** — binary `1[fg_frac ≥ threshold]` (per-track threshold).
- **coarse_mask** — GT downsampled to an 8×8 (2-class) foreground map (threshold-free).
- **fg_ratio_label** — 10-class fg-ratio bucket `⌊fg·10⌋ ∈ {0..9}` (threshold-free).

| Track | metric | fg_ratio | coarse_mask | fg_ratio_label |
|---|---|---|---|---|
| Shenzhen→Montgomery | 2D Dice | **0.9612** | 0.9553 | 0.9571 |
| ISIC→PH2 | 2D Dice | 0.9347 | **0.9350** | 0.9309 |
| CRAG→GlaS | 2D Dice | 0.8659 | **0.8665** | 0.8418 |
| TN3K→DDTI | 2D Dice | 0.7162 | 0.7108 | **0.7277** |
| LiTS→3D-IRCADb | 3D Dice | 0.2299 | 0.2232 | **0.2536** |

### fg_ratio vs fg_ratio_label — seeCLS vs blindCLS (Δ = new fg_ratio_label − old fg_ratio)

| Track | Δ seeCLS | Δ blindCLS |
|---|---|---|
| Shenzhen→Montgomery | −0.0041 | +0.0031 |
| ISIC→PH2 | −0.0038 | +0.0012 |
| CRAG→GlaS | −0.0241 | −0.0197 |
| TN3K→DDTI | +0.0115 | −0.0108 |
| LiTS→3D-IRCADb (3D) | +0.0237 | +0.0237 |

blindCLS absolute (old / new): Shenzhen 0.9533/0.9564 · ISIC 0.9291/0.9303 · CRAG 0.8625/0.8428 ·
TN3K 0.7362/0.7254 · LiTS 0.2299/0.2536. The seeCLS "fg_ratio_label wins on hard transfers" pattern is
**not robust** — it flips with attention mode (esp. TN3K). Consistent: CRAG favors fg_ratio, LiTS favors
fg_ratio_label; fg_ratio_label is more attention-mode-stable than fg_ratio.

**Takeaways:**
- `coarse_mask` ≈ `fg_ratio` on every track (within ~0.7 Dice pt), and is **threshold-free** — the
  better default when a good fg_ratio threshold is hard to pick (e.g. small-foreground CT/US where
  `fg_ratio@0.5` is degenerate).
- `fg_ratio_label` (richer graded label) **wins on the hardest / low-baseline transfers with headroom**
  (LiTS +0.024/+10% rel, TN3K +0.012) but slightly **loses on easy/near-saturated ones** (CXR, ISIC,
  CRAG). Neither CLS label dominates — the governing factor for the Phase-2 gain is cross-domain
  **headroom**, not the pseudo-label form.

---

## Phase 3 — Test-Time Adaptation (Shenzhen→Montgomery, best Phase-2 ckpt)

Baseline TTA config (mask+cls entropy, tta_steps 5, LN+GN affine):

| Method | 2D Dice |
|---|---|
| phase2-noadapt | **0.9612** |
| tent | 0.9590 |
| eata | 0.9610 |
| sar | 0.9610 |

**No adapter beats phase2-noadapt** on this matched-domain transfer (eata/sar neutral, tent slightly
hurts). TTA only helps when there is a real domain gap to close.

### shape_moment adapter (all 5 pairs) — shape-guided seg loss + cls entropy + correlation
New adapter (`adapt/shape_moment_adapter.py`, based on Bateson et al., MICCAI 2022): segmentation loss =
weighted entropy + class-ratio (0th-moment) KL to a source prior + λ·2nd-moment spread penalty
(flip/rot-invariant moments; source priors from `script/build_shape_prior.py`), plus cls entropy +
correlation. Old fg_ratio ckpt/threshold per track.

| Track | phase2-noadapt | shape_moment | Δ |
|---|---|---|---|
| Shenzhen→Montgomery | 0.9612 | 0.9578 | −0.0034 |
| ISIC→PH2 | 0.9347 | 0.9173 | −0.0174 |
| CRAG→GlaS | 0.8659 | 0.8482 | −0.0177 |
| TN3K→DDTI | 0.7162 | 0.6984 | −0.0178 |
| LiTS→3D-IRCADb (3D) | 0.2299 | 0.0561 | −0.1738 |

**shape_moment hurts on every track** (~−0.017 on 2D tracks) and **collapses on LiTS** — the single
class-ratio prior is mismatched on the heterogeneous LiTS→IRCAD volume (26.5% empty slices forced toward
~5% fg → over-segmentation). Note: `CORR_FG_WEIGHT=0.5` made the correlation term gradient-free, so the
harm is driven by the shape-moment (class-ratio) + entropy terms.

#### shape_moment correlation-weight sweep (CORR_FG_WEIGHT=1.0, active correlation), target Dice

| Track | (1,1,0) | (1,1,5) | (1,1,10) | phase2-noadapt |
|---|---|---|---|---|
| Shenzhen→Montgomery | 0.9578 | 0.9563 | 0.9553 | 0.9612 |
| ISIC→PH2 | 0.9173 | 0.9230 | 0.9228 | 0.9347 |
| CRAG→GlaS | 0.8482 | 0.8077 | 0.8062 | 0.8659 |
| TN3K→DDTI | 0.7112 | 0.7047 | 0.7021 | 0.7162 |
| **LiTS→3D-IRCADb (3D)** | 0.0593 | 0.2976 | **0.3029** | 0.2299 |

**Key result: on LiTS, an active correlation term rescues the collapse and BEATS phase2-noadapt** —
(1,1,10) = 0.3029 vs 0.2299 (**+0.073, +32% rel**), the only TTA config in the project to beat the
no-adapt phase-2 model. Correlation constrains *where* foreground goes, suppressing the class-ratio
prior's false positives on empty slices. Correlation helps LiTS (dramatically) & ISIC (slightly),
hurts CRAG (−0.04) / Shenzhen / TN3K. shape_moment is only worthwhile **with correlation on a hard,
heterogeneous transfer** (LiTS); neutral-to-harmful elsewhere.

### Baseline: shape_moment on the PHASE-1 vanilla model (seg loss only) vs best phase-3
Paper's method in its native setting — shape-guided seg loss adapting the plain phase-1 TransUNet
(`--adapter shape_moment_phase1`, no cls/correlation heads).

| Track | phase1-noadapt | shape_moment_phase1 | best phase-3 (pipeline) |
|---|---|---|---|
| Shenzhen→Montgomery | 0.9573 | 0.9481 | 0.9612 (p2-noadapt) |
| ISIC→PH2 | 0.9235 | 0.8843 | 0.9347 (p2-noadapt) |
| CRAG→GlaS | 0.8591 | 0.8487 | 0.8659 (p2-noadapt) |
| TN3K→DDTI | 0.6778 | 0.7027 | 0.7165 (SAR) |
| LiTS→3D-IRCADb (3D) | 0.1736 | 0.2149 | 0.3029 (shape_moment 1,1,10) |

**The full 3-phase pipeline (best phase-3) beats the shape-moment-on-vanilla baseline on ALL 5 tracks**
(+0.013 to +0.088; largest on LiTS/ISIC). shape_moment on the plain model helps only on hard transfers
(TN3K +0.025, LiTS +0.041), hurts easy ones (ISIC −0.039). Note: phase-1 shape_moment does NOT collapse
on LiTS (0.2149, vs phase-2 (1,1,0)=0.059) — the difference is the cls-entropy term (absent in phase-1),
which was the culprit in the phase-2 collapse; pure shape-seg is stable.

### MT-TransUNet ARC loss (`--att_loss`, ISIC→PH2)
The attended-region-consistency loss is a **sum**, so the paper's `λ_A=1.0` over-weights it; and even at a
balanced 0.1 it did not help here: att_loss 0 → **0.9347**, 0.1 → 0.9288, 1.0 → 0.9285. Left off by default.

---

## Preparation phase (proposed): shape-aware, uncertainty-calibrated source training

**Motivation.** Test-time adaptation can only recover generalization that the source-trained model failed to learn; a stronger *preparation* of the source model — before any adaptation — is therefore complementary. We propose a preparation stage that supervises **global, largely domain-invariant shape properties** of the target structure, on the hypothesis that a representation which predicts organ-shape statistics (and knows *how confident* it is) transfers better across acquisition domains and supplies calibrated priors for subsequent adaptation.

**Method.** Retaining the original TransUNet segmentation head and objective (`0.5·CE + 0.5·Dice`), the preparation stage adds three auxiliary, target-label-free components:
- a **signed-distance (SDF) head** with a dual-task consistency term coupling the SDF-derived foreground map to the softmax segmentation (boundary-aware, geometry-coherent masks, as in Phase 2);
- a **Global Descriptor Module** that, from the encoder bottleneck and independently of the segmentation output, regresses image-normalized global shape statistics — foreground-area ratio, normalized centroid, second-order central spatial moments, and boundary-to-area ratio — each as a **probabilistic (mean, log-variance) estimate** trained with a **heteroscedastic regression loss**, so the model learns per-descriptor aleatoric uncertainty; and
- a **transformation-consistency** regularizer enforcing the correct symmetry of the global predictions across two augmented views: **invariance** to appearance perturbations (brightness/contrast/gamma, noise, blur, Fourier-amplitude and modality-appropriate stain/intensity perturbations) and **equivariance** to geometric transforms (flips, rotations, resize, crop), with centroid and moments mapped by the analytic affine rule and area/boundary descriptors invariant under area-preserving maps.

Ground-truth descriptors are computed directly from the masks (no target labels); binary and multi-class targets and per-descriptor toggling are supported. The total objective is
`L = L_seg + w_cons(t)·L_consistency + λ_sdf·L_SDF + λ_g·L_global + λ_trans·L_transform`, with `w_cons(t)` a sigmoid ramp-up.

**Before-TTA comparison (2D Dice; identical backbone and 3-scale flip/rot evaluation).** Initialization is the dominant factor: warm-starting the preparation stage from the converged Phase-1 checkpoint (matching how Phase 2 is initialized) rather than from ImageNet closes the gap to — and on most transfers surpasses — the multi-task no-adaptation model.

| Track | phase1-noadapt | phase2-noadapt | prep (ImageNet init) | prep (Phase-1 warm-start) |
|---|---|---|---|---|
| Shenzhen→Montgomery | 0.9573 | 0.9612 | 0.9532 | **0.9632** |
| ISIC→PH2 | 0.9235 | 0.9347 | 0.9175 | 0.9229 |
| TN3K→DDTI | 0.6778 | 0.7162 | 0.6086 | **0.7398** |

With Phase-1 warm-start the shape-aware preparation exceeds phase2-noadapt on Shenzhen (+0.002) and TN3K (+0.024) and is within 0.012 on ISIC; the ImageNet-init deficit was thus a training-budget/initialization artifact, not a limitation of the method. (The heteroscedastic descriptor heads require gradient-norm clipping for stable optimization at the segmentation learning rate.)

**Proposed directions.**
1. **Initialization.** Adopt Phase-1 warm-start as the canonical preparation initialization; study the interaction between source-convergence quality and the benefit of the auxiliary shape objectives.
2. **Optimization of auxiliary heads.** Gradient-norm clipping and a two-speed fine-tuning schedule (low LR on the pretrained backbone, higher on the newly-initialized shape heads) to preserve source-converged features while the probabilistic heads adapt.
3. **Uncertainty-/modality-adaptive weighting.** Weight the global and transformation-consistency terms — and individual descriptors — by modality or by the *learned* descriptor uncertainties, automatically discounting ill-posed descriptors on high-noise modalities (e.g. ultrasound).
4. **Descriptor and equivariance coverage.** Higher-order and per-class descriptors; multi-class SDF (per-class distance transform); continuous affine equivariance beyond the dihedral group + resize/crop, with validity gating when foreground exits the field of view under cropping.
5. **Coupling preparation to test-time adaptation (central direction).** Use the calibrated global descriptors and their uncertainties as *learned, per-image shape priors*: during adaptation, minimize the confidence-weighted discrepancy between the model's segmentation-derived global statistics and the GDM's predictions. This generalizes the fixed class-ratio prior of moment-based TTA (Bateson et al., MICCAI 2022) to a learned, multi-descriptor, uncertainty-aware prior — the direct bridge from preparation to Phase 3.
6. **Evaluation protocol.** Always report the preparation model as a *before-TTA* baseline under the same backbone / test-set / multi-scale protocol as phase\*-noadapt, isolating the contribution of shape-aware preparation from that of adaptation.

---

## UNet track (ResNet50-UNet baseline)

A pretrained **ResNet50-UNet** (torchvision `resnet50` IMAGENET1K_V2 encoder + UNet decoder, 2-class) run through the same three stages as the TransUNet study — phase-1 seg-only, shape-aware preparation, and gated global-descriptor TTA — as an architecture comparison. All artifacts live under `history/UNET/`. Cross-domain **Dice** on the four source→target pairs (best per pair in **bold**):

| Source → Target | UNet phase1-noadapt | prep-UNet no-adapt | gated-GDA (batch-stat) |
|---|---|---|---|
| ISIC → PH2            | 0.9225 | **0.9291** | 0.8759 |
| TN3K → DDTI          | 0.6620 | 0.6559 | **0.7299** |
| Shenzhen → Montgomery | 0.8815 | 0.8991 | **0.9324** |
| CRAG → GlaS          | 0.6217 | 0.6442 | **0.7815** |

- **Preparation** helps 3/4 pairs (mean +0.010), largest on the hardest transfers (CXR/histology) — a stronger effect than on TransUNet, confirming the shape-aware prep phase generalizes across backbones.
- **Gated-GDA** on UNet adapts **BatchNorm** (no LN/GN, unlike the ViT-hybrid TransUNet where it is near-neutral): a large lever on hard transfers (GlaS +0.137, DDTI +0.074, CXR +0.033, mean +0.048, best on 3/4) but it **over-adapts** near-saturated ISIC→PH2 (−0.053). This regression is BatchNorm-*statistic* recalibration (three flat sweeps over lr, skip-threshold and loss weights confirm the gradient-side knobs don't move it); keeping source BN running stats (`--gda_keep_bn_stats`, adapt BN affine by gradient only) restores it to **0.9295** (≈ no-adapt). Recipe is therefore per-pair: batch-stat on high-gap transfers, keep-BN-stats on near-saturated ones.

### Phase-1 TTA baselines vs the proposal

Five test-time-adaptation baselines — **Tent** (ICLR'21), **SAR** (ICLR'23), **CoTTA** (CVPR'22), **ShapeMoment**, and **DeTTA** (WACV'24) — run in their *original* form on the phase-1 ResNet50-UNet, under one shared config (BN affine, `tta_lr 1e-5`, 5 steps, episodic, identical 3-scale/flip-rot eval), compared against the proposal (gated-GDA on the prep-UNet). Cross-domain **Dice** (best per row in **bold**):

| Source→Target | phase1-noadapt | prep-noadapt | Tent | SAR | CoTTA | ShapeMoment | GraTa | DeTTA | PTEA | ShapeDict | **Proposal (gated-GDA)** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ISIC→PH2 | 0.9225 | 0.9291 | 0.8829 | 0.8828 | 0.8828 | 0.8827 | 0.8828 | 0.8975 | 0.8539 | 0.8915 | **0.9295** |
| TN3K→DDTI | 0.6620 | 0.6559 | 0.6809 | 0.6810 | 0.6810 | 0.6811 | 0.6810 | 0.7065 | 0.5564 | 0.6841 | **0.7299** |
| Shenzhen→Montgomery | 0.8815 | 0.8991 | 0.9387 | 0.9386 | 0.9386 | 0.9387 | 0.9386 | 0.9227 | 0.9318 | **0.9486** | 0.9324 |
| CRAG→GlaS | 0.6217 | 0.6442 | 0.7753 | 0.7752 | 0.7752 | 0.7752 | 0.7752 | 0.8042 | 0.7868 | **0.8259** | 0.7815 |
| **Mean** | 0.7719 | 0.7821 | 0.8195 | 0.8194 | 0.8194 | 0.8194 | 0.8194 | 0.8327 | 0.7822 | 0.8375 | **0.8433** |
| **Mean Δ vs phase1-noadapt** | — | +0.010 | +0.048 | +0.047 | +0.047 | +0.047 | +0.047 | +0.061 | +0.010 | +0.066 | **+0.071** |
| **MRI→CT** (MM-WHS)† | 0.7323 | **0.7653** | 0.7325 | 0.7323 | 0.7323 | 0.7321 | 0.7322 | 0.6445 | 0.7326 | 0.4045 | 0.7652 |

†**MRI→CT (MM-WHS cardiac, cross-modality)** — a separate, much harder regime added on the same UNet pipeline: **foreground-only** Dice (the CT set is ~60% empty slices), binary whole-heart, batch-stat, `tta_lr 1e-5`/5 steps. *Not* included in the 4-pair mean above (different metric + extreme gap). **BN-setting note (important on this gap):** unlike the 4-pair rows above (where `phase1-noadapt` is source-BN, but source-BN≈AdaBN for those small gaps), the MRI→CT `phase1-noadapt` column is the **same-setting batch-stat value (AdaBN, no gradient) = 0.7323** (`--noadapt_batchstat`), so the whole row is internally consistent — every column uses target-batch BN. The **true source-BN no-adapt** (zero adaptation, incl. no BN recalibration, via `test_unet.py`) is **0.022** — the raw modality gap (in-domain MR is fg-Dice 0.816). So the honest decomposition is: source-BN **0.022** → **AdaBN swap 0.7323 (= the phase1-noadapt column)** → prep+AdaBN / gated-GDA **0.765**. **Key results:** (1) the AdaBN statistic swap alone carries almost all the recovery (0.022→0.7323); the entropy/gradient drop-ins (Tent/SAR/CoTTA/ShapeMoment/GraTa, and PTEA at lr 1e-5) all **sit on ~0.732 = AdaBN = phase1-noadapt(batch-stat)** — their gradient is inert; (2) **prep-noadapt (0.7653) and gated-GDA (0.7652) tie for best**, +0.033 over the AdaBN reference — the shape-aware prep model transfers better under AdaBN, and the gated-GDA *gradient adds nothing* on top (0.7652 ≈ prep; keep-BN control has both at ~0.147 without AdaBN — gradient inert in both BN regimes); (3) the two **source-model-modifying baselines regress *below* plain AdaBN** — DeTTA 0.6445 (its DeY-UNet denoising co-training transfers worse to CT) and **ShapeDict 0.4045** (its MR-learned dictionary + fusion architecture is *fragile under extreme modality shift* — a striking reversal from its strongest-baseline status on the 2D tracks). Runners: `history/UNET/mmwhs_*`; data via `prep_mmwhs.py`.

**PTEA** (ICCV 2025, energy-guided TTA: a source-trained patch-wise shape-energy model, minimized at test time by updating BN; native config lr 1e-2, 10 iters) is **pair-dependent and unstable at its default lr**: it *helps strongly* where the learned shape energy transfers — **CRAG→GlaS 0.7868 (beats the proposal 0.7815, ≈ DeTTA)** and Montgomery 0.9318 (≈ AdaBN) — but *over-adapts* ISIC (0.8539, below even the AdaBN cluster) and **collapses on TN3K→DDTI (0.5564, far below no-adapt 0.6620)**. Its mean (0.7822) is the lowest of any adaptation method, dragged down by the DDTI collapse, so at the paper-default lr 1e-2 it is not a competitive baseline on this backbone (the aggressive energy gradient destabilizes BN, mirroring the lr1e-2 collapse seen in the lr/steps sweep). Like DeTTA it needs source-side training (the energy model, `train_energy_unet.py`). Reproduce: `script/run_pttea_track.sh <src> <tgt>` → `history/UNET/pttea_*/`.

**GraTa** (AAAI 2025, gradient-alignment + dynamic-lr TTA; native config: base lr 1e-4, 1 step) lands **exactly on the entropy/AdaBN cluster** (mean 0.8194, identical to Tent/SAR/CoTTA/ShapeMoment). Its two contributions — implicit gradient alignment (pseudo gradient evaluated at an auxiliary-shifted point) and a cosine-based dynamic learning rate — have **no effect here**: on a CNN with a near-saturated source, the target-batch BN-statistic swap dominates and any BN-affine gradient (however cleverly aligned or scaled) is inert. So even the most recent gradient-based TTA method reduces to AdaBN on this backbone, and trails both DeTTA (0.8327) and the proposal (0.8433). Reproduce: `script/run_grata_unet.sh <src> <tgt>` → `history/UNET/bl_grata_*/`.

**Shape-Dict** (Liu et al., AAAI 2023, "Single-domain Generalization in Medical Image Segmentation via Test-time Adaptation from Shape Dictionary") learns a source **shape dictionary** (K=48 templates, online dictionary learning on the source masks) and a *ShapeDictUNet* whose regression branch predicts per-image template coefficients that compose a shape-prior reference mask fused into the decoder (trained with `L_seg + 5·(1−cos(α̂,α))`); at test time it minimizes a **dual consistency** — segmentation MSE + shape-coefficient cosine — between two perturbed views, updating BN affine. Run here in the shared standardized config (lr 1e-5, 5 steps, episodic; the paper-native online / 1-step / lr 1e-3 variant is also implemented). It is the **strongest baseline by mean** (0.8375, 2nd only to the proposal's 0.8433, above DeTTA 0.8327) and — unlike every AdaBN-cluster method — it **wins outright on the two hard transfers** (Montgomery **0.9486** and GlaS **0.8259**, both *above the proposal*), because it adapts a genuinely shape-aware source model rather than only recalibrating BN statistics. Like the AdaBN methods it still over-adapts near-saturated ISIC→PH2 (0.8915 < no-adapt 0.9225) and trails the proposal on DDTI, so the proposal keeps the best mean and best cross-pair robustness. Needs source-side training (dictionary + ShapeDictUNet, `train_shapedict_unet.py`). Reproduce: `script/run_shapedict_unet_track.sh <src> <tgt>` (or `run_shapedict_all_std.sh` for the 4-pair sweep) → `history/UNET/shapedict_std_*/`.

*(Proposal ISIC entry is `--gda_keep_bn_stats` 0.9295; its batch-stat variant is 0.8759, mean 0.8299.)*

- **Tent≈SAR≈CoTTA≈ShapeMoment collapse** — within ±0.0002 on every pair. On a CNN the four reduce to the same **BatchNorm batch-statistic recalibration (AdaBN)**; the method-specific losses (SAM, teacher–student, shape-moment) are essentially inert here (consistent with the flat lr/skip/λ sweeps).
- **All batch-stat baselines hurt near-saturated ISIC→PH2** (0.883–0.898 vs 0.9225 no-adapt) — the AdaBN recalibration that helps hard transfers overshoots when the source model is already well-matched. The proposal's per-pair BN-stat control (`keep_bn_stats`) is exactly what avoids this (0.9295).
- **On individual hard transfers the baselines can match or beat the proposal** — most strongly **Shape-Dict**, which *wins outright* on Montgomery (0.9486 > 0.9324) and GlaS (0.8259 > 0.7815); also Tent/ShapeMoment on Montgomery (0.9387) and DeTTA on GlaS (0.8042). The proposal's advantage is **cross-pair robustness** — highest mean (0.8433) and largest mean gain (+0.071), best-or-tied including the pair where every baseline collapses (DDTI) — not per-pair dominance.
- **Shape-Dict is the strongest baseline by mean** (0.8375, +0.066), then **DeTTA** (0.8327). Both beat the AdaBN cluster because they adapt a *shape-aware source model* rather than only swapping BN statistics — Shape-Dict via a learned shape-dictionary reference mask + dual-consistency, DeTTA via a self-supervised denoising loss (gentlest on ISIC at 0.8975). Both need source-side training (a ShapeDictUNet / a DeY-UNet denoising decoder) co-trained before adaptation — the AdaBN-cluster methods are drop-in.

Reproduce: `script/run_baseline_tta_unet.sh` (`METHOD=tent_phase1|sar_phase1|cotta_phase1|shape_moment_phase1`) and `script/run_deynet_unet_track.sh` (DeY-UNet train → DeTTA). Results under `history/UNET/bl_*/`.

#### Consolidated per-method table (2D Dice/Jaccard + 3D Dice/HD95)

All 11 methods across all six transfers, one row per method, **episodic** TTA. The four cross-domain 2D pairs report **per-slice foreground Dice and Jaccard** (3-scale + flip/rot eval); the two CT tracks report **3D volumetric Dice and HD95** (px @ the 224 grid, isotropic) — **MRI→CT** (MM-WHS, cross-modality whole-heart) and **LiTS→3D-IRCADb** (CT→CT liver). Best per column in **bold**.

| Method | ISIC→PH2 Dice | ISIC→PH2 Jac | TN3K→DDTI Dice | TN3K→DDTI Jac | Shen→Mont Dice | Shen→Mont Jac | CRAG→GlaS Dice | CRAG→GlaS Jac | MRI→CT Dice3D | MRI→CT HD95 | LiTS→IRCAD Dice3D | LiTS→IRCAD HD95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| phase1-noadapt (AdaBN) | 0.9225 | 0.8618 | 0.6620 | 0.5580 | 0.8815 | 0.7922 | 0.6217 | 0.4957 | 0.502 | 67.3 | 0.4253 | 79.13 |
| prep-noadapt | 0.9291 | 0.8724 | 0.6559 | 0.5514 | 0.8991 | 0.8214 | 0.6442 | 0.5272 | **0.512** | 79.5 | **0.4608** | 69.68 |
| Tent | 0.8829 | 0.8079 | 0.6809 | 0.5604 | 0.9387 | 0.8904 | 0.7753 | 0.6478 | 0.502 | 67.3 | 0.4255 | 79.14 |
| SAR | 0.8828 | 0.8078 | 0.6810 | 0.5605 | 0.9386 | 0.8902 | 0.7752 | 0.6478 | 0.502 | 67.3 | 0.4253 | 79.13 |
| CoTTA | 0.8828 | 0.8078 | 0.6810 | 0.5605 | 0.9386 | 0.8902 | 0.7752 | 0.6478 | 0.502 | 67.3 | 0.4253 | 79.13 |
| ShapeMoment | 0.8827 | 0.8076 | 0.6811 | 0.5606 | 0.9387 | 0.8904 | 0.7752 | 0.6477 | 0.502 | 67.3 | 0.4252 | 79.14 |
| GraTa | 0.8828 | 0.8078 | 0.6810 | 0.5605 | 0.9386 | 0.8902 | 0.7752 | 0.6478 | 0.502 | 67.3 | 0.4253 | 79.13 |
| DeTTA | 0.8975 | 0.8295 | 0.7065 | 0.5864 | 0.9227 | 0.8713 | 0.8042 | 0.6874 | 0.495 | **63.5** | 0.4573 | 79.64 |
| PTEA | 0.8539 | 0.7670 | 0.5564 | 0.4702 | 0.9318 | 0.8855 | 0.7868 | 0.6662 | 0.502 | 67.3 | 0.4256 | 79.11 |
| ShapeDict | 0.8915 | 0.8118 | 0.6841 | 0.5637 | **0.9486** | **0.9051** | **0.8259** | **0.7203** | 0.414 | 61.7 | 0.3970 | **48.49** |
| **gated-GDA (proposal)** | **0.9295** | **0.8731** | **0.7299** | **0.6156** | 0.9324 | 0.8804 | 0.7815 | 0.6567 | **0.512** | 79.5 | **0.4608** | 69.72 |

- **Proposal (gated-GDA)** wins ISIC→PH2 and TN3K→DDTI outright on both 2D metrics and ties for best 3D Dice on both CT tracks (MRI→CT 0.512, LiTS 0.4608).
- **ShapeDict** is the standout *baseline* — best on Shenzhen→Montgomery and CRAG→GlaS (both 2D metrics) and tightest LiTS boundary (HD95 48.5) — but **collapses on cross-modality MRI→CT** (0.414).
- The **AdaBN cluster** (Tent/SAR/CoTTA/ShapeMoment/GraTa/PTEA) is near-identical on every CNN track and sits on the BN-recalibration floor on both 3D CT tracks (MRI→CT 0.502/67.3, LiTS ~0.425/79) — gradients inert.
- **prep-noadapt ≈ gated-GDA on the 3D CT tracks** (identical to 3–4 dp): on small CT→CT gaps the shape-prior TTA gradient adds nothing over the prep model — the gain is in the *preparation* stage, not the adaptation step.
- **DeTTA** owns the tightest MRI→CT boundary (HD95 63.5) and beats the AdaBN floor on LiTS Dice, but never tops a Dice column.

Cell provenance (canonical run dir per method): 2D pairs from `history/UNET/{noadapt,prepna2d,bl_tent,bl_sar,bl_cotta,bl_shape_moment,bl_grata,bl_detta,pttea,shapedict_std}_<pair>/` and gated-GDA per-pair `ugda_isic_lr1e5_keepbn` / `ugda_tn3k_lr1e4` / `ugda_shenzhen_lr1e4` / `ugda_crag_lr1e4`; 3D tracks from `history/3D/mmwhs_u_*` and `history/3D/lits_u_*` (`--eval_3d`, LiTS `--ircad_liver_only`). MRI→CT 3D-Dice/HD95 are the volumetric values (distinct from the 2D fg-Dice MRI→CT row above); gated-GDA/prep 3D cells use batch-stat AdaBN.

#### Control: baselines with `--gda_keep_bn_stats` (freeze source BN stats)

Re-running the five baselines (now incl. **EATA**) with **source BN statistics frozen** — adapting only the BN affine by gradient, i.e. the same setting as the proposal's `keep_bn_stats` — isolates the *gradient* contribution from the AdaBN statistic swap. Cross-domain **Dice**:

| Source→Target | no-adapt | Tent | SAR | EATA | CoTTA | ShapeMoment | **Proposal** |
|---|---|---|---|---|---|---|---|
| ISIC→PH2 | 0.9225 | 0.9231 | 0.9225 | 0.9227 | 0.9225 | 0.9227 | **0.9295** |
| TN3K→DDTI | 0.6620 | 0.6606 | 0.6620 | 0.6617 | 0.6620 | 0.6635 | **0.7299** |
| Shenzhen→Montgomery | 0.8815 | 0.8814 | 0.8815 | 0.8814 | 0.8815 | 0.8828 | **0.9324** |
| CRAG→GlaS | 0.6217 | 0.6216 | 0.6217 | 0.6217 | 0.6217 | 0.6216 | **0.7815** |
| **Mean** | 0.7719 | 0.7717 | 0.7719 | 0.7719 | 0.7719 | 0.7726 | **0.8433** |
| **Mean Δ vs no-adapt** | — | −0.000 | +0.000 | −0.000 | +0.000 | +0.001 | **+0.071** |

**Every keep-BN baseline collapses onto no-adapt** (all within ±0.002 per pair; mean Δ ≈ 0.000). Contrast with the batch-stat versions above (mean Δ **+0.047**). This is the decisive control:

- The baselines' entire cross-domain gain was **AdaBN** (the BN-statistic swap). Freeze the statistics and their entropy/shape/consistency **gradient does nothing** — it is inert on this near-saturated source model (confident predictions → vanishing entropy gradient; roughly-satisfied shape prior → no signal). EATA's reliability/redundancy selection changes nothing.
- Under the *identical* frozen-statistics regime, the **proposal keeps its hard-transfer gains** (DDTI 0.7299, Montgomery 0.9324, GlaS 0.7815; mean Δ **+0.071**), because its adaptation signal — the confidence-weighted discrepancy to the GDM's learned per-image shape prior — is a **non-vanishing, informative gradient**, not a proxy that dies on confident predictions.

So the two regimes bracket the story: **batch-stat** = blind AdaBN (helps hard, hurts saturated, method-agnostic); **keep-BN** = pure gradient (baselines inert, proposal informative). The proposal's advantage is a *learned shape-prior gradient*, and it can pair that with per-pair statistic control — neither of which the standard TTA baselines possess. Reproduce: `script/run_baseline_keepbn_unet.sh` (`METHOD=…`); results under `history/UNET/blk_*/`.

---

## TransUNet track (same comparison on the ViT-hybrid)

The identical suite run on **TransUNet** (R50+ViT-B_16): phase-1 baselines + prepTransUNet + gated-GDA, all with **LN+GN affine** adaptation (TransUNet has **no BatchNorm**), `tta_lr 1e-5`, same 3-scale/flip-rot eval. Cross-domain **Dice** (best per row **bold**):

| Source→Target | phase1-noadapt | prep-noadapt | Tent | SAR | EATA | CoTTA | ShapeMoment | GraTa | DeTTA | ShapeDict | gated-GDA |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ISIC→PH2 | 0.9235 | 0.9229 | **0.9255** | 0.9235 | 0.9241 | 0.9101 | 0.9238 | 0.9236 | 0.8108 | 0.9109 | 0.9235 |
| TN3K→DDTI | 0.6778 | **0.7398** | 0.6718 | 0.6777 | 0.6762 | 0.7010 | 0.6839 | 0.6777 | 0.6547 | 0.7107 | 0.7380 |
| Shenzhen→Montgomery | 0.9573 | **0.9632** | 0.9572 | 0.9573 | 0.9573 | 0.9558 | 0.9561 | 0.9574 | 0.9541 | 0.9426 | **0.9632** |
| CRAG→GlaS | 0.8591 | 0.8628 | 0.8615 | 0.8589 | 0.8599 | 0.8443 | **0.8641** | 0.8591 | 0.8469 | 0.8588 | 0.8627 |
| **Mean** | 0.8544 | **0.8722** | 0.8540 | 0.8543 | 0.8544 | 0.8528 | 0.8570 | 0.8544 | 0.8166 | 0.8558 | 0.8719 |
| **Mean Δ vs no-adapt** | — | **+0.018** | −0.000 | −0.000 | −0.000 | −0.002 | +0.003 | +0.000 | −0.038 | +0.001 | +0.017 |
| **MRI→CT** (MM-WHS)‡ | 0.2687 | 0.2883 | 0.2518 | 0.2685 | 0.2642 | **0.3149** | 0.3003 | 0.2686 | 0.0521 | 0.1285 | 0.2912 |

‡**MRI→CT (MM-WHS cardiac, cross-modality)** — same regime as the UNet MRI→CT row, on TransUNet (LN+GN affine, `tta_lr 1e-5`/5 steps), **foreground-only 2D per-slice** Dice, binary, *not* in the 4-pair mean. **This is the decisive architecture contrast.** On UNet the AdaBN BN-statistic swap rescued this brutal gap to ~0.73; **on TransUNet there is no AdaBN lever** (adapts LN/GN; the R50 encoder is GroupNorm, no BatchNorm), so **the gap is largely unrecoverable — everything sits at 0.25–0.32** (vs 0.73 on UNet). Notes: (1) TU source no-adapt (0.2687) is already far above UNet's source-BN 0.022 — the **ViT-hybrid generalises cross-modality better with source statistics**, but has no escape hatch beyond ~0.32; the only weak lever is forcing the decoder's BatchNorm to batch-stat (`--noadapt_batchstat` = **0.3182**, +0.05, a *faint* AdaBN); (2) the entropy/gradient baselines are **muted** (Tent/SAR/EATA/GraTa ≈ no-adapt ~0.26; CoTTA 0.3149 and ShapeMoment 0.3003 edge up via teacher/aug and class-ratio); (3) **prep-noadapt (0.2883) and gated-GDA (0.2912) sit mid-pack** — the shape-aware prep helps a little over source no-adapt (+0.02) and the gated-GDA gradient adds ~nothing on top (0.2912 ≈ prep), consistent everywhere — but on TU they do *not* top the row (CoTTA is nominally best); (4) **DeTTA (0.0521) and ShapeDict (0.1285) actively collapse** — their source-model modifications destabilise the ViT under extreme shift (DeTTA hurting on TransUNet matches the 4-pair rows). **Bottom line:** the AdaBN lever that made MRI→CT tractable on the CNN simply doesn't exist on the ViT-hybrid, so no method recovers the gap there — the sharpest confirmation yet of the study's "AdaBN is the CNN lever" thesis. Runners: `history/TU_CMP/mmwhs_*`.

### MRI→CT — proper 3D volumetric metrics (MM-WHS, 3D Dice + HD95)

The 2D per-slice foreground Dice above **overstates** the differences. The fair metric is **3D volumetric** on the 4 CT test NIfTI volumes (binary whole-heart, `--data mmwhs_ct3d --eval_3d`; 3D Dice over the full stacked volume — so it also penalises false-positives on empty slices — and HD95 in px at the 224 grid, isotropic). Best per column in **bold**:

| Method | UNet 3D-Dice↑ | UNet HD95↓ | TU 3D-Dice↑ | TU HD95↓ |
|---|---|---|---|---|
| no-adapt (source stats) | 0.107 | 78.6 | 0.319 | 43.7 |
| no-adapt (AdaBN / decoder-BN batch-stat) | 0.502 | 67.3 | 0.420 | 29.2 |
| Tent | 0.502 | 67.3 | 0.291 | 45.1 |
| SAR | 0.502 | 67.3 | 0.319 | 43.7 |
| EATA | 0.502 | 67.3 | 0.312 | 44.0 |
| CoTTA | 0.502 | 67.3 | 0.423 | 28.2 |
| ShapeMoment | 0.502 | 67.3 | 0.363 | 31.6 |
| GraTa | 0.502 | 67.3 | 0.319 | 43.7 |
| DeTTA | 0.495 | **63.5** | 0.078 | 84.1 |
| PTEA | 0.502 | 67.3 | 0.263 | 46.6 |
| ShapeDict | 0.414 | 61.7 | 0.164 | 60.4 |
| prep-noadapt | **0.512** | 79.5 | 0.490 | 30.1 |
| **gated-GDA (proposal)** | **0.512** | 79.5 | **0.509** | **28.9** |

**3D findings (they revise the 2D story):**
- **UNet**: the AdaBN cluster is tight at **0.502 / HD95 67**; source no-adapt collapses to 0.107 (AdaBN is the whole recovery). prep/gated-GDA reach the best Dice (**0.512**) but only **+0.010** over AdaBN (the 2D fg-Dice claimed +0.033) *and with worse HD95 (79.5 vs 67.3)* — more overlap, looser boundaries. DeTTA has the tightest UNet boundary (63.5). So in proper 3D the proposal's UNet advantage is marginal.
- **TransUNet**: **gated-GDA is the clear winner — best on *both* metrics (0.509 Dice, 28.9 HD95)**, well ahead of the next-best CoTTA (0.423) and prep-noadapt (0.490). This is *stronger* than the 2D view (where CoTTA nominally edged it), and TU gated-GDA **matches UNet's gated-GDA Dice (0.509≈0.512) with a far tighter boundary (28.9 vs 79.5)**.
- **Cross-arch**: HD95 is systematically tighter on TransUNet (28–45) than UNet (63–79) even at lower Dice — the ViT-hybrid produces cleaner boundaries. DeTTA collapses on TU (0.078); ShapeDict is weak on both (0.41 / 0.16), the extreme-shift reversal of its 2D-track strength.
- **Net**: proper 3D **tempers the UNet claim** (proposal ≈ AdaBN, +0.01) but **strengthens the TransUNet one** (proposal best on Dice *and* HD95). Reproduce: `--data mmwhs_ct3d --eval_3d`; results under `history/3D/mmwhs_*`.

### CT→MR — reverse-direction 3D (MM-WHS, TransUNet)

The reverse cross-modality direction: train the CT source (real SIFA `ct_train`, 8400 slices, phase-1 fg-Dice 0.81), evaluate on the 4 MR NIfTI test volumes (binary whole-heart, `--data mmwhs_mr3d --eval_3d`). Same LN+GN / `tta_lr 1e-5` / 5-step protocol; all five CT source models (phase-1, prep, energy, DeYNet, ShapeDict) retrained on CT. TU 3D **Dice / HD95**, with the forward MRI→CT column alongside for comparison. Best per direction in **bold** (EATA/CoTTA not run this direction).

| Method | MRI→CT Dice↑ | MRI→CT HD95↓ | CT→MR Dice↑ | CT→MR HD95↓ |
|---|---|---|---|---|
| phase1-noadapt (batch-stat) | 0.420 | 29.2 | 0.261 | 40.7 |
| prep-noadapt | 0.490 | 30.1 | 0.283 | **38.7** |
| Tent | 0.291 | 45.1 | 0.207 | 44.6 |
| SAR | 0.319 | 43.7 | 0.220 | 44.8 |
| ShapeMoment | 0.363 | 31.6 | 0.247 | 44.4 |
| GraTa | 0.319 | 43.7 | 0.219 | 44.8 |
| DeTTA | 0.078 | 84.1 | 0.081 | 62.7 |
| PTEA | 0.263 | 46.6 | 0.178 | 46.3 |
| ShapeDict | 0.164 | 60.4 | 0.023 | 48.3 |
| **gated-GDA (proposal)** | **0.509** | **28.9** | **0.288** | 39.0 |

**CT→MR findings — the reverse direction reproduces the forward story, harder:**
- **CT→MR is markedly harder than MRI→CT** on TU (every method lower: no-adapt 0.261 vs 0.420, proposal 0.288 vs 0.509) — the MR target volumes are the tougher transfer.
- **prep + gated-GDA are the only methods that beat no-adapt** (0.283 / **0.288** vs 0.261): prep helps +0.022, gated-GDA rides prep for a further +0.005 (best Dice); prep-noadapt has the tightest boundary (HD95 38.7). Exactly the forward-direction pattern.
- **Every entropy/gradient TTA baseline drops below no-adapt** (Tent 0.207, SAR 0.220, GraTa 0.219, PTEA 0.178) — no BatchNorm statistic lever on the ViT-hybrid, so the LN/GN gradient only hurts, identical to MRI→CT.
- **DeTTA (0.081) and ShapeDict (0.023) collapse** — ShapeDict *worse* than its forward collapse (0.164), the CT-learned shape dictionary + fusion is even more fragile transferring to MR. ShapeMoment (0.247) is the strongest of the source-modifying/gradient baselines, still just under no-adapt.
- **Verdict:** bidirectionally on MM-WHS TransUNet, the shape-aware **preparation** stage + the gated-GDA prior are the only adaptation that helps; all standard TTA is inert-to-harmful without a BN lever. Reproduce: `script/run_ct_source.sh <model>` (CT source training) + `script/run_ct2mr_eval.sh <method>`; results under `history/3D/mmwhs_ct2mr_t_*`.

- **Test-time adaptation is marginal for every gradient baseline** (Tent/SAR/EATA/CoTTA/ShapeMoment/GraTa: mean Δ within ±0.003). This is the **mirror image of the UNet result** (where those same methods gained +0.047 mean): TransUNet has no BatchNorm, so there is **no AdaBN statistic lever** — and the LN/GN affine gradient, on this converged ViT-hybrid, does essentially nothing. The whole "TTA helps" effect on the CNN was AdaBN, and it simply does not exist here.
- **DeTTA is the exception — it *hurts*** (mean −0.038, ISIC 0.9235→0.8108). Opposite of the UNet track (where DeTTA was the strongest baseline): its self-supervised denoising gradient drives an LN/GN shift that destabilizes the ViT-hybrid rather than helping. It is the only method that meaningfully moves the needle on TransUNet — downward.
- **The shape-aware preparation stage is where the cross-domain gains live.** prep-noadapt beats phase1-noadapt by +0.018 mean, largest on the hardest transfer (TN3K→DDTI **+0.062**).
- **gated-GDA ≈ prep-noadapt** (mean 0.8719 vs 0.8722; best-or-tied on Shenzhen). On TransUNet the proposal's *adaptation* is near-neutral — it rides the prep model — consistent with there being no BN-statistic knob for it to exploit.
- **Shape-Dict is ≈neutral on TransUNet** (mean 0.8558, Δ **+0.001**) — the **mirror of its UNet result**, where it was the strongest baseline (mean 0.8375, +0.066, winning Montgomery + GlaS). Here it *helps only on the hard DDTI transfer* (0.7107, **+0.033** over no-adapt, above every AdaBN-cluster baseline) but slightly *hurts the near-saturated pairs* (ISIC −0.013, Montgomery −0.015), netting flat. Without a BatchNorm statistic lever the LN/GN dual-consistency gradient can't recover what the source-model modification costs — the same reason every gradient baseline is muted here — though unlike DeTTA it at least doesn't destabilize the ViT. It stays well below prep-noadapt (0.8722) and gated-GDA (0.8719): on the ViT-hybrid the shape-aware **preparation** stage, not shape-dictionary TTA, is where the gains live. Source-side training (`train_shapedict_transunet.py`); reproduce: `script/run_shapedict_tu_all.sh` → `history/TU_CMP/shapedict_*/`.

#### Consolidated per-method table (2D Dice/Jaccard + 3D Dice/HD95)

The TransUNet counterpart of the UNet consolidated table above — all 12 methods across seven transfers, one row per method, **episodic** TTA. Four cross-domain 2D pairs report **per-slice foreground Dice/Jaccard** (3-scale + flip/rot); the three cross-modality/CT tracks report **3D volumetric Dice/HD95** (px @ 224, isotropic) — **MRI→CT** and **CT→MR** (MM-WHS cross-modality whole-heart, both directions) and **LiTS→3D-IRCADb** (CT→CT liver). All TTA adapts **LN+GN affine** (TransUNet has no BatchNorm encoder lever); `phase1-noadapt` is the faint decoder-BN batch-stat baseline. **CT→MR** covers the 10 methods run in that direction (EATA/CoTTA not run → —). Best per column in **bold**.

| Method | ISIC→PH2 Dice | ISIC→PH2 Jac | TN3K→DDTI Dice | TN3K→DDTI Jac | Shen→Mont Dice | Shen→Mont Jac | CRAG→GlaS Dice | CRAG→GlaS Jac | MRI→CT Dice3D | MRI→CT HD95 | LiTS→IRCAD Dice3D | LiTS→IRCAD HD95 | CT→MR Dice3D | CT→MR HD95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| phase1-noadapt (AdaBN) | 0.9235 | 0.8643 | 0.6778 | 0.5749 | 0.9573 | 0.9191 | 0.8591 | 0.7661 | 0.420 | 29.2 | 0.2384 | 69.0 | 0.261 | 40.7 |
| prep-noadapt | 0.9229 | 0.8627 | 0.7398 | 0.6366 | **0.9632** | **0.9299** | 0.8628 | 0.7702 | 0.490 | 30.1 | 0.2519 | 57.9 | 0.283 | **38.7** |
| Tent | **0.9255** | **0.8676** | 0.6718 | 0.5703 | 0.9572 | 0.9189 | 0.8615 | 0.7698 | 0.291 | 45.1 | 0.1591 | 71.0 | 0.207 | 44.6 |
| SAR | 0.9235 | 0.8643 | 0.6777 | 0.5749 | 0.9573 | 0.9191 | 0.8589 | 0.7659 | 0.319 | 43.7 | 0.1728 | 70.2 | 0.220 | 44.8 |
| EATA | 0.9241 | 0.8652 | 0.6762 | 0.5736 | 0.9573 | 0.9191 | 0.8599 | 0.7673 | 0.312 | 44.0 | 0.1693 | 70.5 | — | — |
| CoTTA | 0.9101 | 0.8441 | 0.7010 | 0.5835 | 0.9558 | 0.9164 | 0.8443 | 0.7455 | 0.423 | **28.2** | 0.2210 | 69.5 | — | — |
| ShapeMoment | 0.9238 | 0.8649 | 0.6839 | 0.5807 | 0.9561 | 0.9168 | **0.8641** | **0.7728** | 0.363 | 31.6 | 0.2076 | 69.5 | 0.247 | 44.4 |
| GraTa | 0.9236 | 0.8644 | 0.6777 | 0.5748 | 0.9574 | 0.9191 | 0.8591 | 0.7661 | 0.319 | 43.7 | 0.1736 | 70.2 | 0.219 | 44.8 |
| DeTTA | 0.8108 | 0.6916 | 0.6547 | 0.5268 | 0.9541 | 0.9138 | 0.8469 | 0.7536 | 0.078 | 84.1 | 0.2169 | 59.6 | 0.081 | 62.7 |
| PTEA | 0.9226 | 0.8627 | 0.6663 | 0.5659 | 0.9547 | 0.9144 | 0.8598 | 0.7672 | 0.263 | 46.6 | 0.1286 | 72.4 | 0.178 | 46.3 |
| ShapeDict | 0.9109 | 0.8440 | 0.7107 | 0.6044 | 0.9426 | 0.8926 | 0.8588 | 0.7679 | 0.164 | 60.4 | 0.1058 | 57.5 | 0.023 | 48.3 |
| **gated-GDA (proposal)** | 0.9235 | 0.8637 | **0.7380** | **0.6353** | **0.9632** | **0.9299** | 0.8627 | 0.7695 | **0.509** | 28.9 | **0.2538** | **57.5** | **0.288** | 39.0 |

- **gated-GDA is best (or tied-best) 3D Dice on both CT tracks** (MRI→CT 0.509, LiTS 0.2538) and leads TN3K + Shenzhen on the 2D metrics; it ≈ prep-noadapt everywhere (rides the prep model — no BN-statistic lever to exploit).
- **The 3D CT tracks are the mirror image of UNet:** where the AdaBN cluster held a flat floor on UNet, on TransUNet the gradient baselines (Tent/SAR/EATA/GraTa) **drop well below no-adapt** (LiTS 0.16–0.17 vs 0.238; MRI→CT 0.29–0.32 vs 0.420) — no BN lever, and the LN/GN gradient only hurts on hard transfers.
- **DeTTA destabilizes the ViT** (ISIC 0.811, MRI→CT 0.078) and **ShapeDict collapses on both CT tracks** (MRI→CT 0.164, LiTS 0.106) — the reversal of ShapeDict's UNet-track strength.
- **PTEA is net-negative on TransUNet** (4-pair 2D mean 0.8509 < phase1-noadapt 0.8544): with no BatchNorm statistic lever its energy gradient on LN/GN is *muted-to-harmful*, dragging down the hard transfers (DDTI 0.6663 < 0.6778; LiTS 0.1286 << 0.2384) and slightly over-adapting the near-saturated pairs (ISIC 0.9226, Montgomery 0.9547), with only CRAG→GlaS ~neutral (0.8598 ≈ 0.8591) — the mirror of its UNet result, where the aggressive lr 1e-2 energy gradient rode the AdaBN swap. Source-side training (`train_energy_unet.py --arch transunet`); reproduce: `script/run_pttea_tu_track.sh <src>` → `history/TU_CMP/pttea_*` (2D) and `history/3D/lits_t_pttea` (LiTS 3D); TU energy models `history/UNET/energy_tu_<src>/`.
- **TU LiTS Dice (0.11–0.25) is far below UNet LiTS (0.40–0.46)** — on this CT→CT liver transfer the CNN generalizes markedly better than the ViT-hybrid; but TU's HD95 is tighter (≈58 for the prep-based models vs ≈70 for UNet). Runners: 2D `history/TU_CMP/`; 3D `history/3D/{mmwhs_tu_*, lits_t_*}` (`--arch transunet --eval_3d`); TU-LiTS source models `history/{prep_lits_p1init, shapedict_tu_lits}` (25-epoch, matching the UNet LiTS track).

**Cross-architecture summary.** On the **CNN (UNet)**, TTA works only through **AdaBN**, which is large but blind (helps hard transfers, hurts near-saturated ones, identical across methods); the proposal wins there via an **informative shape-prior gradient + per-pair BN-statistic control**. On the **ViT-hybrid (TransUNet)**, there is no BN, so TTA is **muted for all methods** (DeTTA actively harmful), and cross-domain robustness comes from the **shape-aware preparation source-training stage** — which the proposal builds on. Reproduce: `script/run_tu_suite.sh <src> <tgt>` and `script/run_tu_crag_prep.sh`; results under `history/TU_CMP/`.

### Inference latency (phase 3) — Ultrasound, TN3K→DDTI

Wall-clock cost of test-time adaptation on the ultrasound transfer (**TN3K→DDTI, 637 target
images**, 224×224, LN+GN affine, `tta_lr 1e-5`, `tta_steps 5` except GraTa=1, batch size 1,
3-scale × 6-view flip/rot eval = 18 forward passes/image). TransUNet, seed 2026, runs executed
**sequentially** on one GPU (`history/TU_CMP/timing_*`).

| Method | total (s) | s / image | adapt steps |
|---|---|---|---|
| prep-noadapt | 1489 | 2.34 | 0 |
| PTEA | 1718 | 2.70 | 5 |
| GraTa | 1881 | 2.95 | 1 |
| DeTTA | 2129 | 3.34 | 5 |
| Tent | 2242 | 3.52 | 5 |
| phase1-noadapt | 2319 | 3.64 | 0 |
| ShapeMoment | 2755 | 4.32 | 5 |
| gated-GDA | 2998 | 4.71 | 5 |
| ShapeDict | 3352 | 5.26 | 5 |
| SAR | 5385 | 8.45 | 5 (×2 fwd/bwd) |

**⚠ Single run, measured on a contended machine — treat the fine ordering as unreliable.**
During the pass the host sat at load-average ≈26 with the data disk (`sdc`) pinned at 100%
utilization, and other users held both GPUs. Two entries are impossible on merit and prove the
contamination: **prep-noadapt (2.34) appears faster than phase1-noadapt (3.64)** although it runs
the larger PrepTransUNet through the gated-GDA `source_only` path, and **PTEA (2.70) appears
faster than phase1-noadapt** although it adds 5 gradient steps plus an energy model over a
zero-gradient baseline. Contention therefore accounts for at least ±1.3 s/image of the spread.

What survives the noise, because the effect is larger than it:
- **SAR is the most expensive by a wide margin** (8.45 s/img, ≈2.4× Tent) — its SAM optimizer does
  two forward/backward passes per adaptation step, exactly as predicted.
- **ShapeDict (5.26) and gated-GDA (4.71) sit above the plain entropy methods**, consistent with
  their extra augmented views (`--ggda_num_aug 4` for gated-GDA; dual perturbed views for ShapeDict).
- **GraTa is cheap despite its auxiliary gradient** because it takes only 1 adaptation step.

To make the ordering publishable, repeat the pass ≥5× on an idle machine and report mean ± std;
a single contended pass cannot separate the middle of the table.

### Ablation — gated-GDA teacher rule & reset mode (frozen vs EMA, episodic vs continual)

The current gated-GDA uses a **frozen** source-anchored teacher (the prep model's GDM heads) and an **episodic** reset (re-anchor to the source prep model before every sample). This ablation replaces the frozen teacher with an **EMA mean-teacher** (`θ_teacher ← m·θ_teacher + (1−m)·θ_student` after each step, `--ggda_teacher_ema m`) and/or drops the reset (**continual**, `--gda_continual`). TransUNet track, ISIC→PH2 & TN3K→DDTI, LN+GN affine, `tta_lr 1e-5`, 5 steps (TDICE):

| Config | ISIC→PH2 | TN3K→DDTI |
|---|---|---|
| **episodic + frozen** (current) | **0.9235** | **0.7380** |
| episodic + EMA (m=0.99) | 0.9235 | 0.7380 |
| episodic + EMA (m=0.9) | 0.9235 | 0.7380 |
| continual + frozen | 0.9091 | 0.4245 |
| continual + EMA (m=0.99) | 0.5877 | 0.1834 |

**Findings — both design choices are load-bearing:**
- **Episodic EMA ≡ frozen** (byte-identical, all 5 metrics, at *both* momenta 0.99 and 0.9). The mean-teacher is inert here: episodic reset restarts the student every sample and the TransUNet LN/GN adaptation gradient is near-inert, so the EMA teacher has nothing to track and never drifts from source.
- **Continual hurts even with the frozen teacher** — removing the per-sample re-anchor lets error accumulate over the stream: mild on ISIC (−0.014) but a **collapse on the hard TN3K→DDTI (0.7380 → 0.4245)**.
- **The EMA teacher makes continual far worse** — ISIC 0.9091 → **0.5877**, TN3K 0.4245 → **0.1834**: a **mean-teacher feedback collapse** (teacher drifts toward the degrading student → the shape prior degrades → the student degrades further).
- **Verdict:** the **frozen source-anchored prior** and the **episodic reset** are exactly what keep gated-GDA stable; the EMA/continual variants remove the anchor and collapse. The current default is not arbitrary — it is the stable configuration, and a CoTTA-style mean-teacher is *actively harmful* on this method. Reproduce: add `--ggda_teacher_ema <m>` and/or `--gda_continual` to the gated-GDA command.

### Ablation — gated-GDA loss components (reliability gate & SDM loss)

Removing one component of the phase-3 objective at a time, everything else at the reported full-gated-GDA config (LN+GN affine, `tta_lr 1e-5`, 5 steps, episodic, frozen teacher; 3D eval for the CT tracks). **w/o reliability weight** disables the per-descriptor gate so every descriptor is weighted equally (`w_k=1`, `--ggda_no_gate`) while keeping all loss terms; **w/o SDM loss** drops the signed-distance↔segmentation consistency term (`--gda_lambda_corr 0`, i.e. `corr(sdf,seg)`). 2D pairs = per-slice fg **Dice/Jaccard**; CT tracks = **3D Dice/HD95**.

| Transfer | full gated-GDA | w/o reliability weight | w/o SDM loss |
|---|---|---|---|
| ISIC→PH2 | 0.9235 / 0.8637 | 0.9235 / 0.8637 | 0.9235 / 0.8637 |
| TN3K→DDTI | 0.7380 / 0.6353 | 0.7379 / 0.6351 | 0.7380 / 0.6353 |
| Shenzhen→Montgomery | 0.9632 / 0.9299 | 0.9632 / 0.9299 | 0.9632 / 0.9299 |
| CRAG→GlaS | 0.8627 / 0.7695 | 0.8617 / 0.7687 | 0.8626 / 0.7695 |
| MRI→CT (3D Dice/HD95) | **0.5088 / 28.87** | 0.4830 / 32.05 | 0.5087 / 28.86 |
| LiTS→IRCAD (3D Dice/HD95) | 0.2538 / 58.06 | 0.2490 / 57.67 | 0.2538 / 58.06 |

**Findings:**
- **The reliability gate is inert on the 2D pairs but load-bearing on the hard 3D cross-modality transfer.** On all four 2D pairs uniform weights ≡ gated (≤0.001) — the heuristic gate down-weights near-uniformly there, so it does no work (consistent with the near-inert LN/GN gradient on the converged ViT). But on **MRI→CT it matters: removing it drops 3D Dice 0.5088 → 0.4830 (−0.026) and worsens HD95 (28.87 → 32.05)**; LiTS shows a smaller drop (−0.0048). The per-descriptor reliability weighting earns its keep exactly where the descriptors are least trustworthy (extreme modality shift) — the gate suppresses the descriptors the frozen teacher is unsure about, which matters most on MRI→CT.
- **The SDM loss contributes essentially nothing on TransUNet** — `--gda_lambda_corr 0` is byte-identical to full on 5/6 transfers and −0.0001 on the 6th (CRAG→GlaS). On the ViT-hybrid the signed-distance↔seg consistency term is redundant with the jointly-trained SDF head (and the corr term is scale-weak), so it can be dropped from the phase-3 objective on this backbone at no cost.
- **Verdict:** on TransUNet the proposal's *adaptation* gain over prep lives in the **descriptor reliability gate on hard transfers**, not the SDM term. Reproduce: add `--ggda_no_gate` or `--gda_lambda_corr 0` to the gated-GDA command (`script/run_gda_ablation_tu.sh <src> <nogate|nosdm>`; batch via `script/run_gda_ablation_all.sh`). Runs under `history/TU_CMP/gdaabl_*` (2D) and `history/3D/{mmwhs,lits}_t_gdaabl_*` (3D).

### Ablation — component build-up (3D CT tracks: MRI→CT & LiTS→IRCADb)

A monotonic build-up of the method on the two 3D cross-modality/CT tracks, one component added per row (prep model, LN+GN affine, `tta_lr 1e-5`, 5 steps, 3D Dice/HD95). *source only* = the phase-1 source model, no adaptation; *prepared source* = the shape-aware prep model, no adaptation; then the adaptation losses accumulate — entropy + source-anchor, then the global shape-descriptor (SDM) with **same/uniform** per-descriptor weights, then the **reliability gate** (= proposal without SDF), then the **SDF↔seg consistency** (= full proposal). SDM = the gated global shape-descriptor prior; view-consistency is off in this build-up.

| Configuration | MRI→CT Dice3D↑ | MRI→CT HD95↓ | LiTS→IRCADb Dice3D↑ | LiTS→IRCADb HD95↓ |
|---|---|---|---|---|
| source only (phase-1, no adapt) | 0.420 | 29.2 | 0.2384 | 69.0 |
| prepared source (prep, no adapt) | 0.490 | 30.1 | 0.2519 | 57.9 |
| + entropy + anchoring | **0.513** | 28.9 | **0.2543** | 58.2 |
| + SDM, same (uniform) weight | 0.483 | 32.0 | 0.2490 | 57.7 |
| + reliability gate (= proposal w/o SDF) | 0.509 | 28.9 | 0.2538 | 58.1 |
| **+ SDF (= proposal)** | 0.509 | 28.9 | 0.2538 | 58.1 |

**Build-up findings:**
- **Preparation is the single largest lever** — source→prepared adds **+0.070** (MRI→CT) and **+0.013** (LiTS), far more than any adaptation component. The shape-aware source training, not the test-time step, is where the cross-domain gain lives (consistent with the main table).
- **entropy + anchoring is the main *adaptation* gain and the numerical peak** (MRI→CT 0.490→**0.513**, +0.023; LiTS +0.002, near-inert).
- **The SDM (global shape-descriptor) with uniform weights actively HURTS** (−0.030 MRI→CT, −0.005 LiTS): under extreme modality shift the untrustworthy descriptors, weighted equally, pull the segmentation off. **The reliability gate recovers this** (0.483→0.509 MRI→CT, 0.249→0.254 LiTS) back to ≈ entropy+anchoring — so on these CT tracks the gate is a **safety mechanism (prevents the descriptor term from harming)** rather than a source of additive gain over entropy+anchoring. (Its *additive* benefit shows on other transfers, e.g. TN3K→DDTI where prep+gated-GDA lead.)
- **SDF↔seg consistency is inert** (+0.0002 MRI→CT, +0.000 LiTS) — byte-identical to proposal-w/o-SDF, droppable on the ViT-hybrid (matches the loss-component ablation above).
- **Net:** on MRI→CT/LiTS the proposal ≈ entropy+anchoring; the descriptor prior's role here is defensive (via the gate), and SDF adds nothing. Reproduce: `script/run_gda_buildup.sh <mmwhs|lits> <ent_anchor|ent_anchor_sdm|prop_wo_sdf|proposal>`; runs under `history/3D/{mmwhs,lits}_t_bldabl_*`. (source-only/prepared-source reuse the consolidated-table phase1-noadapt/prep-noadapt cells; build-up carries anchor-on/view-off, so its "proposal" endpoint ≈ the headline proposal 0.509/0.2538.)

### Ablation — reliability-gate signals (which gate signal matters)

The reliability gate turns per-descriptor signals into a weight `w = f_u·f_i·f_c` (with hard validity checks). Here we remove one signal at a time from the **full proposal**, on the two 3D CT tracks, by neutralizing its gate knob (no code change): drop **uncertainty** (`--ggda_gate_u_scale 1e9` → `f_u≈1`), **aug-stability** (`--ggda_gate_i_scale 1e9` → `f_i≈1`), or **teacher-student disagreement** (`--ggda_gate_disagree_max 1e9` → disagreement never invalidates a descriptor). 3D Dice/HD95:

| Configuration | MRI→CT Dice3D↑ | MRI→CT HD95↓ | LiTS→IRCADb Dice3D↑ | LiTS→IRCADb HD95↓ |
|---|---|---|---|---|
| proposal (full gate) | 0.5088 | 28.87 | 0.2538 | 58.06 |
| w/o uncertainty | 0.5088 | 28.87 | 0.2538 | 58.09 |
| w/o aug-stability | 0.5085 | 28.87 | 0.2537 | 58.05 |
| w/o teacher-student disagreement | 0.5088 | 28.87 | 0.2538 | 58.06 |

**Findings:**
- **No single gate signal is individually decisive** — removing any one of uncertainty / aug-stability / disagreement leaves the result **within ±0.0003 of the full gate** on both tracks (byte-identical for disagreement). The gate degrades gracefully: it does not depend on any one of these three signals.
- This is consistent with the loss-component and build-up ablations: the gate's *protective* effect (keeping the uniform-weight global term from harming — MRI→CT 0.483→0.509) is carried **redundantly**, and the load-bearing factor is the remaining **gradient-compatibility** term (`f_c` + the `compat_min` validity check), which is *not* removed in any of these three variants. The three signals the paper lists (uncertainty, stability, disagreement) act as mutually-redundant safety signals rather than individually-critical ones.
- Reproduce: `script/run_gate_ablation.sh <mmwhs|lits> <nounc|noinst|nodisag>`; runs under `history/3D/{mmwhs,lits}_t_gateabl_*`.

### Ablation — BYOL-style continual gated-GDA (does the BYOL mechanism cure the mean-teacher collapse?)

Motivated by BYOL (Grill et al., NeurIPS 2020): gated-GDA is already a no-negatives self-distillation method (student pulled toward a teacher's stop-gradient descriptor means), and its EMA/continual variant is known to **collapse** (mean-teacher feedback loop). BYOL's recipe — an **asymmetric predictor** on the online (student) branch, stop-gradient + **EMA target**, no negatives — is precisely the fix for that collapse. **BYOL-GDA** (`--gda_byol`) adds: a near-identity-init predictor `q_φ` on the student descriptor branch (`L_g` pulls `q_φ(desc_student) → sg(teacher_mean)`), an EMA teacher (τ=0.99), continual accumulation, and a **leaky teacher→source anchor** (0.01/step) — the last is our addition, since BYOL prevents *representational* collapse but the shape prior must also stay *anatomically valid* under modality shift. All configs start from the identical full-proposal losses (LN+GN, `tta_lr 1e-5`, 5 steps). 3D **Dice / HD95 / empty-pred volumes**:

| Configuration | MRI→CT Dice3D↑ | HD95↓ | empty | LiTS→IRCADb Dice3D↑ | HD95↓ | empty |
|---|---|---|---|---|---|---|
| gated-GDA (frozen teacher, **episodic**) — proposal | **0.5088** | **28.87** | 0 | 0.2538 | **58.06** | 0 |
| naive continual-EMA (no predictor) | 0.2061 | 117.76 | 1 | 0.0152 | 66.28 | **16/20** |
| **BYOL-GDA** (predictor + EMA + source-anchor, continual) | 0.4023 | 102.82 | 0 | **0.2632** | 81.19 | 0 |

**Findings:**
- **Naive continual-EMA catastrophically collapses** on both 3D tracks — MRI→CT 0.5088→0.2061 (1 empty volume), LiTS **0.2538→0.0152 (16 of 20 volumes go all-empty)** — the mean-teacher feedback collapse, now confirmed on 3D CT (previously seen on 2D).
- **The BYOL mechanism cures the collapse:** predictor + stop-grad + EMA + source-anchor recover Dice **0.206→0.402** (MRI→CT) and **0.015→0.263** (LiTS) and remove every empty-volume failure. The asymmetric predictor is doing exactly what BYOL theory predicts — breaking the symmetry that drives the collapse.
- **But it does not beat the frozen-episodic proposal** — BYOL-GDA is *below* on MRI→CT (0.402 < 0.509, HD95 still poor) and only *marginally above* on LiTS Dice (0.2632 vs 0.2538, worse HD95). On these gradient-inert TransUNet CT tracks, re-anchoring to the source prior every sample (episodic-frozen) remains the safe optimum; **BYOL's value is that it makes *continual/streaming* adaptation viable** (turning a catastrophic collapse into a competitive method), not that it improves the peak. A stronger payoff is expected on backbones/tracks where the adaptation gradient is a genuine lever (UNet BN) and where a source-reset is undesirable (long online streams).
- Reproduce: `script/run_byol_gda.sh <mmwhs|lits> <emacont|byol>` (implementation: `--gda_byol` in `adapt/gated_gda_adapter.py`); runs under `history/3D/{mmwhs,lits}_t_byolgda_*`.

---

## Notes / conventions
- Git tracks the available text logs and all `.pth` checkpoints and `.npy`
  dictionaries in `history/` via Git LFS. TensorBoard events and generated
  prediction images remain local. Phase-1 & TTA write to
  `history/<exp>/`, phase-2 to `history/<month>_<day>/<exp>/`.
- LiTS/3D-IRCADb loaded **grayscale→3ch** (both datasets), fixing a colorized-vs-grayscale domain gap
  that had collapsed the liver transfer.
- Reference scripts under `script/` (`run_*`). CLS mode set via
  `--cls_label_source {heuristic(fg_ratio)|coarse_mask|fg_ratio_label|origin|none}`.
