# SLIDE: Selective Latent Intervention for Structure-Aware Single-Image Dehazing

Official PyTorch implementation of **SLIDE**.

SLIDE treats single-image dehazing as a selective edit in an invertible latent space. A Glow backbone encodes the hazy image. During decoding, a self-conditioned modulation (SCM) module predicts channel-wise statistical corrections from the input itself, and a CBAM-guided soft gate blends the corrected and original latents, so regions that are already clear are left largely untouched. Training uses paired hazy/clear images; inference needs only the hazy image.

## Results

| Benchmark | Protocol | PSNR (dB) | SSIM |
| --- | --- | ---: | ---: |
| O-HAZE | RESIDE pre-training + O-HAZE fine-tuning, 10-image test split | 24.83 | 0.880 |
| RESIDE-SOTS | RESIDE training | 30.13 | 0.950 |
| NH-HAZE | dataset-specific training, 5-image test split | 19.04 | 0.681 |
| Dense-HAZE | dataset-specific training, 5-image test split | 16.40 | 0.471 |

| Model | Blocks / flows | Params | GMACs (256 x 256) | Latency (NVIDIA L40) |
| --- | --- | ---: | ---: | ---: |
| SLIDE-Lite | 1 / 4 | 1.28 M | 41.6 | 25.84 ms |
| SLIDE | 3 / 8 | 16.59 M | 133.9 | 86.73 ms |

## Installation

```bash
git clone https://github.com/alfinnurhalim/SLIDE.git
cd SLIDE
pip install -r requirements.txt
```

Tested with Python 3.10 and PyTorch 2.2.0.

## Weights

| Model | Config | Checkpoint |
| --- | --- | --- |
| SLIDE, NH-HAZE | `configs/nhhaze.yaml` | [Google Drive](https://drive.google.com/file/d/1aGyFaX1JBcnaXAR1bIQRq8tqPJSYS6G4/view) |
| SLIDE, Dense-HAZE | `configs/densehaze.yaml` | [Google Drive](https://drive.google.com/file/d/1Fne-KuODgU7hVx8vY1XGYdy4l0WMjAAk/view) |
| SLIDE, O-HAZE | `configs/ohaze.yaml` | coming soon |
| SLIDE, RESIDE | `configs/reside_sots.yaml` | coming soon |
| SLIDE-Lite | `configs/slide_lite.yaml` | coming soon |

Save them in `weights/` as `slide_nhhaze.pth.tar` and `slide_densehaze.pth.tar` (the names used below). The released checkpoints are full training checkpoints (they include the optimizer state); `tools/strip_checkpoint.py` keeps only the weights.

The training loss uses the normalized VGG-19 encoder `vgg_normalised.pth` (from AdaIN). It is downloaded to `weights/` automatically on first use (requires `gdown`).

## Data

Each dataset is a folder of paired images, matched by sorted filename:

```text
data/NH-HAZE/
├── trainA/   hazy training images
├── trainB/   clear training images
├── valA/     (optional) hazy validation images
├── valB/     (optional) clear validation images
├── testA/    hazy test images
└── testB/    clear test images
```

Datasets: [RESIDE](https://sites.google.com/view/reside-dehaze-datasets), [O-HAZE](https://data.vision.ee.ethz.ch/cvl/ntire18/o-haze/), [NH-HAZE](https://data.vision.ee.ethz.ch/cvl/ntire20/nh-haze/), [Dense-HAZE](https://data.vision.ee.ethz.ch/cvl/ntire19/dense-haze/).

## Usage

**Inference**

```bash
python inference.py --config configs/nhhaze.yaml --checkpoint weights/slide_nhhaze.pth.tar \
    --input path/to/hazy_images --output results/ --keep-size
```

**Evaluation** (per-image PSNR / SSIM, as reported in the paper)

```bash
python tools/evaluate.py --config configs/nhhaze.yaml --checkpoint weights/slide_nhhaze.pth.tar \
    --data-root data/NH-HAZE --out results/nhhaze
```

**Training**

```bash
python train.py --config configs/nhhaze.yaml --data-root data/NH-HAZE

# O-HAZE: pre-train on RESIDE, then fine-tune
python train.py --config configs/reside_sots.yaml --data-root data/RESIDE
python train.py --config configs/ohaze.yaml --data-root data/O-HAZE \
    --init output/reside_sots/checkpoints/last.pth.tar
```

Outputs go to `output/<config name>/`: loss and metric CSVs, `best_metrics.json`, and checkpoints (`last`, `epoch_XXX_{val,test}`, `best_{val,test}_{psnr,ssim}`). Learning-rate milestones in `lr_steps` are counted in iterations; `lr_step_epochs` gives them in epochs.

**Model size and speed** (Tables 9 and 10)

```bash
python tools/profile_model.py --blocks 1 --flows 4   # SLIDE-Lite
python tools/profile_model.py --blocks 3 --flows 8   # SLIDE
```

**Downstream detection on RTTS** (Table 8; needs `ultralytics` and `pycocotools`)

```bash
bash experiments/rtts_yolov8/run_rtts_yolov8.sh configs/nhhaze.yaml weights/slide_nhhaze.pth.tar
```

RTTS is expected at `data/RTTS` in VOC layout (`JPEGImages/`, `Annotations/`, `ImageSets/Main/test.txt`).

## Repository structure

```text
slide/                 model, losses, dataset, utilities
  model.py             Glow backbone, additive coupling, SCM + CBAM soft gating
  modulation.py        self-conditioned modulation (Eq. 13)
  layers.py            ActNorm, invertible 1x1 conv, CBAM attention
  losses.py            VGG-19 content loss (relu1_1, relu2_1)
configs/               one config per experiment
train.py               training
inference.py           dehaze images
tools/                 evaluation, profiling, checkpoint stripping
experiments/rtts_yolov8/   downstream object detection
```

## Citation

Citation details will be added once the paper is published.

## Acknowledgements

The Glow implementation builds on [glow-pytorch](https://github.com/rosinality/glow-pytorch), and the VGG-19 encoder weights come from [pytorch-AdaIN](https://github.com/naoto0804/pytorch-AdaIN). Attention follows [CBAM](https://arxiv.org/abs/1807.06521).

## License

[MIT](LICENSE)
