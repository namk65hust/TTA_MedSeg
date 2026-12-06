# [AAAI'27]Reliability-Aware Structural Test-Time Adaptation for Medcical Image Segmentation

**Propose** adapts a prepared segmentation model to each unlabeled target image. A frozen teacher estimates shape descriptors and their uncertainty. A reliability gate weights the descriptors used to update the student's normalization parameters.

## Installation

Use Python 3.10 and a CUDA-capable GPU for training. Run the following commands from the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run Propose on TN3K → DDTI

Use [run.sh](run.sh) for all three stages. Set the paths to the prepared source and target datasets and the [TransUNet R50–ViT-B/16 weights](https://github.com/Beckschen/TransUNet).

```bash
export GSTU_DATA_ROOT=/path/to/datasets
export GSTU_VIT_NPZ=/path/to/R50+ViT-B_16.npz
```

1. **Train the student** on TN3K segmentation masks.

   ```bash
   bash run.sh train transunet --data tn3k --epoch 101 --output_dir runs/tn3k/source
   ```

2. **Prepare the structural heads** using the source checkpoint.

   ```bash
   bash run.sh prepare transunet --data tn3k --epoch 50 --no-load_imagenet_pretrain \
       --stage1_pth runs/tn3k/source/last_epoch_101.pth --output_dir runs/tn3k/prep
   ```

3. **Run Propose** on DDTI with the prepared checkpoint. If you already have a prepared checkpoint, start here and set `--checkpoint` to its path.

   ```bash
   bash run.sh propose transunet --data ddti --checkpoint runs/tn3k/prep/prep_last_50.pth \
       --output_dir runs/ddti/propose
   ```

Use a new output directory for each run. The default TN3K and DDTI paths relative to `GSTU_DATA_ROOT` are listed in [utils/paths.py](utils/paths.py). For a different layout, pass `--tn3k_root` to the training and preparation commands and `--ddti_root` to the target command.

The [Propose adapter](adapt/propose.py) implements the target update. Run `bash run.sh propose transunet --help` for options.
