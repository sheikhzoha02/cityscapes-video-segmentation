# Model architecture

## U-Net backbone

The planned segmentation model is a U-Net:

```text
input frames
  → downsampling encoder
  → bottleneck
  → upsampling decoder with skip connections
  → per-pixel class scores
```

The helper modules in `models/model_helpers/` are the usual U-Net pieces:

- `DoubleConv`: two convolution blocks
- `Down`: downsample then double conv
- `Up`: upsample and combine with the skip connection
- `OutConv`: final 1x1 convolution to class scores

`image.png` shows this encoder-decoder layout.

## ConvLSTM bridge

A normal U-Net bottleneck is convolutional. This project adds a ConvLSTM so the bottleneck can carry information across frames.

`ConvLSTM` keeps a hidden state and a cell state with the same spatial size as the feature map. At each frame it computes input, forget, candidate, and output gates with convolutions, then updates:

```text
cell  = forget * previous_cell + input * candidate
hidden = output * tanh(cell)
```

Because the gates are convolutional, the recurrent state stays spatial. That is useful for segmentation, where location matters.

## Why recurrence helps

A single frame may hide a pedestrian behind a car or blur a bicycle. Neighboring frames often still contain that object. The ConvLSTM bridge lets the model use that short-term context before decoding the mask.

## ResUNet comparison

The experiment also used ResUNet models with pretrained ResNet encoders. Those models keep the U-Net skip-connection idea, but start from ImageNet features. In the reported results, ResUNet-34 was stronger than the base recurrent U-Net.

## Current repository state

The ConvLSTM and U-Net helper modules are present. `models/unet_rnn.py` and `utils/helpers.py` are empty in this repository snapshot, so the full training entry point is not self-contained until those files are restored.
