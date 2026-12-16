# Brain MRI Tumor Classifier

Fine-tunes a pretrained ResNet-18 to classify brain MRI slices as tumor / no tumor, with honest evaluation and Grad-CAM heatmaps.

> **Disclaimer: this is not a medical device and is not for diagnosis.**
> It is a research and education project. Do not use its output for any clinical or health decision.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The first training run with pretrained weights downloads the ImageNet ResNet-18 weights, so it needs network access. Pass `--no_pretrained` to train from random initialisation instead.

## Dataset layout

```
data/
  tumor/       # slices with a tumor (class 1)
  no_tumor/    # slices without a tumor (class 0)
```

Images may sit directly in each class folder or in subfolders of it (for example one folder per patient); class folders are searched recursively and hidden files/folders are ignored.

Both folders must exist and contain at least one valid image. Any image format Pillow can read works (RGB, RGBA, grayscale, 16-bit; any size). Images are converted to grayscale, resized to 224x224 and replicated to 3 channels. Non-image or corrupt files are skipped with a warning.

## Usage

Train (about 70/15/15 train/val/test split; keeps the best-validation-loss checkpoint):

```bash
python -m brain_tumor.train --data_dir data --out checkpoints/best.pt
```

Defaults: up to `--epochs 30`, `--batch_size 16`, `--lr 1e-4`, `--weight_decay 1e-4` (AdamW), `--max_grad_norm 1.0` (gradient clipping), `--patience 5` (early stopping), `--seed 42`. The learning rate is halved when validation loss has not improved for 2 epochs (ReduceLROnPlateau). Training stops early after 5 epochs without validation-loss improvement.

Training augmentation is deliberately mild: rotation up to ±10°, shift up to 5%, zoom 0.95–1.05, left-right flip, and ±10% brightness/contrast. Nothing crops, warps or flips vertically.

Writes, next to `--out`:
- the checkpoint, holding the best weights, the exact split (train, val and test file lists), the seed and the training settings;
- `best_history.json`, with train/val loss, accuracy and learning rate for each epoch;
- `best_curves.png`, the loss and accuracy curves.

The test split is only stored, never loaded during training. Weight updates use the train split; checkpoint selection, learning-rate scheduling and early stopping use only the validation split.

Evaluate on the checkpoint's held-out test split:

```bash
python -m brain_tumor.evaluate --checkpoint checkpoints/best.pt --data_dir data
```

Prints the confusion matrix, tumor recall, tumor precision and accuracy, and saves `checkpoints/best_confusion_matrix.png` next to the checkpoint. Use the same `--data_dir` as in training.

Grad-CAM heatmap for one image:

```bash
python -m brain_tumor.gradcam --image data/tumor/example.png --checkpoint checkpoints/best.pt --out outputs/example_overlay.png
```

Writes the image with the tumor-class heatmap overlaid, titled with the predicted class and tumor probability. The heatmap shows where the model looked, not proof that it looked at the right thing.

## Reading the metrics
<img width="400" height="400" alt="image" src="https://github.com/user-attachments/assets/438c086e-06b6-49fa-ae11-82700604df19" />

The confusion matrix has true classes as rows and predicted classes as columns, ordered `no_tumor`, `tumor`:

|                 | pred no_tumor   | pred tumor      |
|-----------------|-----------------|-----------------|
| **true no_tumor** | true negative   | false positive  |
| **true tumor**    | false negative (missed tumor) | true positive |

- **Tumor recall** = TP / (TP + FN): the share of real tumors found. This matters most, because a missed tumor is the costly error.
- **Tumor precision** = TP / (TP + FP): of the slices flagged as tumor, how many really are. Raising recall usually costs precision (more false alarms), so read the two together.
- **Accuracy** can mislead when classes are imbalanced: predicting "no tumor" for everything scores high accuracy with zero recall. Training uses class-weighted loss computed from the train split only, but always check recall.
- **Small test sets are noisy.** With about 250 images the test split holds roughly 38, so one image moves accuracy by about 2.6 points. Don't compare runs on test scores, and don't change settings to raise them: tune on the validation curves, then evaluate on test once.

## Duplicate-aware split

MRI datasets often hold several copies of the same slice (re-saved or resized). If copies land in both train and test, the test score is inflated because the model has effectively seen the test image. The split therefore groups images with an identical 8x8 average hash and keeps each group in a single split, stratified by class.

Limitation: only exact hash matches are grouped. Near-duplicates whose hashes differ slightly, and different slices from the same patient, can still straddle splits. Flat (constant) images are not grouped.

## Tests

```bash
python -m pytest
```

Tests run on CPU with synthetic images and no network.
