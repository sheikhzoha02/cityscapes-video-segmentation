# Cityscapes Video Segmentation

A PyTorch project for semantic segmentation of Cityscapes video sequences.

The goal is to use temporal context across frames, not only a single image. The planned architecture is a U-Net style encoder-decoder with a ConvLSTM bridge, compared against ResUNet variants with pretrained ResNet-18 and ResNet-34 encoders.

## Architecture

The encoder downsamples the input frames, ConvLSTM cells carry temporal context at each scale, and the decoder upsamples back to a pixel-wise segmentation map.

![U-Net with ConvLSTM bridge for Cityscapes video segmentation](image.png)

## What this project studies

- Cityscapes left-camera video sequences
- 19 evaluation classes such as road, car, person, and vegetation
- Sequential frames and skip-frame sequences
- Metrics: mean IoU and pixel accuracy
- Qualitative checks with segmentation maps and GIFs

Reported experiment summary from the original write-up:

- base ResUNet: about 24% mIoU
- ResUNet-34 variants: up to about 32% mIoU

## Repository layout

| Path | Role |
|---|---|
| `dataset/cityscapes_video.py` | Cityscapes sequence loader and label encoding |
| `train.py` | Training, validation, metrics, and checkpoints |
| `test.py` | Dataset helper copied into the project root |
| `models/model_helpers/ConvLSTM.py` | ConvLSTM cell used as the temporal bridge |
| `models/model_helpers/` | U-Net building blocks: double conv, down, up, output conv |
| `image.png` | Architecture diagram |

## Notes

| Note | Topic |
|---|---|
| [`notes/01-overview.md`](notes/01-overview.md) | Problem, dataset, and experiment goal |
| [`notes/02-data-and-training.md`](notes/02-data-and-training.md) | Sequence loading, labels, loss, and metrics |
| [`notes/03-model-architecture.md`](notes/03-model-architecture.md) | U-Net, ConvLSTM bridge, and ResUNet comparison |

## Run

The original training script expects Cityscapes at:

```text
/home/nfs/inf6/data/datasets/cityscapes/
```

Update that path, then run:

```bash
python train.py
```

A CUDA GPU is expected. The training loop moves batches to `cuda(0)`.
