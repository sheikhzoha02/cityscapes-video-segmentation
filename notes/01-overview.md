# Overview

This project is about **video semantic segmentation** on Cityscapes.

Semantic segmentation assigns a class label to every pixel. In a driving scene those labels include road, sidewalk, building, person, car, and bicycle.

A single-frame model sees one image. A video model can also use neighboring frames. Motion and temporal context can help when an object is partly occluded or blurred in one frame.

## Dataset

Cityscapes provides:

- `leftImg8bit_sequence`: RGB video frames
- `gtFine_sequence`: fine pixel labels

The loader maps the original Cityscapes IDs onto 19 training classes and marks void classes as ignore index `19`.

## Models compared

The original experiment compared:

1. A U-Net with a ConvLSTM bridge, so the bottleneck can remember previous frames
2. ResUNet models with pretrained ResNet-18 or ResNet-34 encoders plus recurrent units

The write-up reports that ResUNet-34 variants performed better, reaching up to about 32% mIoU, while the base ResUNet was about 24% mIoU.

## Evaluation

Two quantitative metrics are used:

- **mIoU**: mean intersection-over-union across classes
- **mAcc**: mean pixel accuracy

Qualitative evaluation uses color segmentation maps and GIFs of predicted sequences.
