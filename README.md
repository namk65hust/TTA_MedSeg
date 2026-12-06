# [AAAI'27]Reliability-Aware Structural Test-Time Adaptation for Medcical Image Segmentation

Official Implementation of Reliability-Aware Structural Test-Time Adaptation for Medcical Image Segmentation, accepted in AAAI 2027.

**Propose** adapts a source-trained segmentation model to an unlabeled target image. A frozen teacher predicts shape descriptors and their uncertainty. A gate weights reliable descriptors when updating the student's normalization parameters. The release includes TENT, SAR, ShapeMoment, TASD, DeTTA, GraTA and PTEA on TransUNet and ResNet50-UNet.

## Installation

From the repository root, on Linux with Python 3.10 and a CUDA-capable GPU for training:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export GSTU_DATA_ROOT=/path/to/datasets
export GSTU_VIT_NPZ=/path/to/R50+ViT-B_16.npz  # TransUNet source initialization
```

Use the R50–ViT-B/16 weights from [TransUNet](https://github.com/Beckschen/TransUNet). ResNet50-UNet uses torchvision weights. Dataset paths relative to `GSTU_DATA_ROOT` are defined in [utils/paths.py](utils/paths.py).

## Transfer cases

Choose the source and target IDs from **the same row**. The source ID selects the training data and source masks. The target ID selects the evaluation loader. Target masks are used for scoring.

| Source → target | Source ID | Target ID | Segmentation task | Evaluation |
|---|---|---|---|---|
| ISIC 2017 → PH2 | `isic` | `ph2` | Skin lesions | 2D |
| TN3K → DDTI | `tn3k` | `ddti` | Thyroid nodules | 2D |
| Shenzhen → Montgomery | `shenzhen` | `montgomery` | Lungs on chest radiographs | 2D |
| CRAG → GlaS | `crag` | `glas` | Colorectal glands | 2D |
| LiTS → 3D-IRCADb | `lits` | `3d-ircadb` | Liver | Slice-wise adaptation, volume scoring |
| MM-WHS MRI → CT | `mmwhs_mr` | `mmwhs_ct3d` | Cardiac structures, binary foreground | Slice-wise adaptation, volume scoring |
| MM-WHS CT → MRI | `mmwhs_ctsrc` | `mmwhs_mr3d` | Cardiac structures, binary foreground | Slice-wise adaptation, volume scoring |

## Train the source model

Set `SRC` and `TGT` to your chosen row and `ARCH` to `transunet` or `unet`. The example variables below select CRAG → GlaS. Use a new output directory for each run. The epoch counts in these examples are configurable.

```bash
SRC=crag
TGT=glas
ARCH=transunet
RUN="runs/${ARCH}/${SRC}"
EPOCHS=50
SOURCE_CKPT="$RUN/source/last_epoch_${EPOCHS}.pth"
opts=()
if [[ $SRC == lits && $ARCH == transunet ]]; then opts+=(--lits_empty_weight 1.0); fi
bash run.sh train "$ARCH" --data "$SRC" --epoch "$EPOCHS" "${opts[@]}" --output_dir "$RUN/source"
```

If you already have a compatible source checkpoint, set `SOURCE_CKPT` to that file and skip source training.

## Run Propose

Prepare the structural heads once per source and backbone, then pass the prepared checkpoint to the target adapter.

```bash
opts=()
if [[ $ARCH == transunet ]]; then opts+=(--no-load_imagenet_pretrain); fi
bash run.sh prepare "$ARCH" --data "$SRC" --epoch 50 --stage1_pth "$SOURCE_CKPT" \
    "${opts[@]}" --output_dir "$RUN/propose-prep"
bash run.sh propose "$ARCH" --data "$TGT" --checkpoint "$RUN/propose-prep/prep_last_50.pth" \
    --output_dir "$RUN/$TGT/propose"
```

## Run a baseline

| Method | Bash method ID | Model and adaptation signal |
|---|---|---|
| TENT | `tent` | Source segmenter, pixel entropy |
| SAR | `sar` | Source segmenter, reliable entropy with sharpness-aware updates |
| ShapeMoment | `shapemoment` | Source segmenter and foreground ratio/spread priors |
| GraTA | `grata` | Source segmenter, entropy and augmentation-consistency gradients |
| TASD | `tasd` | Prepared segmenter with shape dictionary and coefficient head |
| DeTTA | `detta` | Prepared DeY-Net with a denoising decoder |
| PTEA | `ptea` | Source segmenter and a separate frozen shape-energy network |

For TENT, SAR, ShapeMoment or GraTA, use the source checkpoint directly. For ShapeMoment, the reference defaults are `SHAPE_R=0.2`, `SHAPE_D=0.2` and `SHAPE_LAMBDA=1e-4`. Override the first two with source-mask priors when available.

```bash
METHOD=tent  # tent, sar, shapemoment or grata
bash run.sh "$METHOD" "$ARCH" --data "$TGT" --checkpoint "$SOURCE_CKPT" --output_dir "$RUN/$TGT/$METHOD"
```

TASD, DeTTA and PTEA each have a source preparation stage. Run the pair of commands for the method you want, or use an existing matching checkpoint. TASD's trained checkpoint contains the dictionary as the buffer `D`.

```bash
# TASD
bash run.sh prepare-tasd "$ARCH" --data "$SRC" --epoch 50 --stage1_pth "$SOURCE_CKPT" --output_dir "$RUN/tasd-prep"
bash run.sh tasd "$ARCH" --data "$TGT" --checkpoint "$RUN/tasd-prep/shapedict_last_50.pth" --output_dir "$RUN/$TGT/tasd"

# DeTTA
bash run.sh prepare-detta "$ARCH" --data "$SRC" --epoch 40 --stage1_pth "$SOURCE_CKPT" --output_dir "$RUN/detta-prep"
bash run.sh detta "$ARCH" --data "$TGT" --checkpoint "$RUN/detta-prep/deynet_last_40.pth" --output_dir "$RUN/$TGT/detta"

# PTEA
bash run.sh prepare-ptea "$ARCH" --data "$SRC" --stage1_pth "$SOURCE_CKPT" --output_dir "$RUN/ptea-prep"
bash run.sh ptea "$ARCH" --data "$TGT" --checkpoint "$SOURCE_CKPT" \
    --energy_checkpoint "$RUN/ptea-prep/energy_last.pth" --output_dir "$RUN/$TGT/ptea"
```

All methods share the multiscale target evaluator. The episodic adapters reset at each scale. TASD on TransUNet for MM-WHS CT → MRI retains state across target calls, following the repository's online protocol. Use `--lr` and `--steps` to override adaptation defaults. See `bash run.sh --help` for stages and `bash run.sh METHOD ARCH --help` for arguments.
