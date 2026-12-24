# Data and training

## Sequence loader

`dataset/cityscapes_video.py` builds two kinds of samples for each labeled frame:

- **sequential frames**: a contiguous clip around the labeled frame
- **skip / augmented frames**: every second frame from a nearby window

Each sample returns:

- a list of RGB tensors
- the encoded label mask
- an RGB visualization of the label mask

Images are resized with bilinear interpolation. Labels are resized with nearest-neighbor interpolation so class IDs stay intact.

## Label encoding

Cityscapes stores many raw IDs. The loader:

1. maps void IDs to ignore index `19`
2. maps the 19 valid IDs to `0..18`

`decode_segmap` converts those class IDs back to the standard Cityscapes colors for visualization.

## Training loop

`train.py`:

1. loads train and validation sequences
2. builds the segmentation model
3. runs Adam with learning rate `0.0002` for 75 epochs
4. computes cross-entropy on the last predicted frame
5. logs IoU and accuracy
6. saves checkpoints

Validation uses the same metrics and prints mean IoU, mean accuracy, and loss.

## Metrics

For each class, IoU is:

```text
intersection / union
```

Pixel accuracy is the fraction of correctly labeled pixels. The training script averages these values across classes and batches.

## Practical notes

- The dataset path in `train.py` is the original lab path and must be changed for a new machine.
- Training expects CUDA.
- `test.py` currently contains the same Cityscapes loader as the dataset module.
