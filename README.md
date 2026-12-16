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

Both folders must exist and contain at least one valid image. Any image format Pillow can read works (RGB, RGBA, grayscale, 16-bit; any size). Images are converted to grayscale, resized to 224x224 (stretched by default, or aspect-preserving with black padding via `--resize pad`) and replicated to 3 channels. Non-image or corrupt files are skipped with a warning.

## Usage

Train (about 70/15/15 train/val/test split; keeps the best-validation-loss checkpoint):

```bash
python -m brain_tumor.train --data_dir data --out checkpoints/best.pt
```

Defaults: up to `--epochs 30`, `--batch_size 16`, `--lr 1e-4`, `--weight_decay 1e-4` (AdamW), `--max_grad_norm 1.0` (gradient clipping), `--patience 5` (early stopping), `--seed 42`. The learning rate is halved when validation loss has not improved for 2 epochs (ReduceLROnPlateau). Training stops early after 5 epochs without validation-loss improvement.

Training options (defaults keep the earlier behaviour):
- `--strategy full` fine-tunes every layer with one learning rate. `--strategy staged` first trains only the classifier head on the frozen ImageNet backbone (up to `--head_epochs 10`, at `--head_lr 1e-3`). It then reloads the best weights, unfreezes `layer4`, and fine-tunes it at `--backbone_lr 1e-5` while the head uses `--lr 1e-4`. Frozen BatchNorm layers keep their ImageNet statistics. Each stage has its own learning-rate schedule and early stopping, and the best checkpoint is chosen across both stages.
- `--resize stretch` stretches every image to 224x224. `--resize pad` keeps the aspect ratio and pads with black. Evaluation and Grad-CAM read the mode from the checkpoint.
- `--augment current` (default): rotation up to ±10°, shift up to 5%, zoom 0.95–1.05, left-right flip, ±10% brightness/contrast. `--augment conservative`: rotation up to ±5° and left-right flip only. `--augment none`: no augmentation. No preset crops, warps or flips vertically. Validation and test images are never augmented.
- `--split_seed` fixes the data split independently of `--seed`, so training randomness can vary while the test set stays the same.

Writes, next to `--out`:
- the checkpoint, holding the best weights, the exact split (train, val and test file lists), and the complete experiment configuration (strategy, resize, augmentation, learning rates, seeds, duplicate thresholds and the leakage-audit result);
- `best_history.json`, with the stage, train/val loss and accuracy, validation tumor recall, missed tumors, and learning rates for each epoch;
- `best_curves.png`, the loss and accuracy curves.

The test split is only stored, never loaded during training. Weight updates use the train split; checkpoint selection, learning-rate scheduling and early stopping use only the validation split.

Evaluate on the checkpoint's held-out test split:

```bash
python -m brain_tumor.evaluate --checkpoint checkpoints/best.pt --data_dir data
```

Prints the confusion matrix, the number of missed tumors (false negatives) and false alarms, tumor recall, tumor precision and accuracy, and saves `checkpoints/best_confusion_matrix.png` next to the checkpoint. Use the same `--data_dir` as in training.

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

MRI datasets often hold several copies of the same slice, re-saved, resized or re-brightened. If copies land in both train and test, the test score is inflated because the model has effectively seen the test image. Two images count as duplicates if any of these holds:
- their 16x16 difference hashes differ in at most 16 of 256 bits;
- their 64x64 grayscale versions have a pixel correlation of at least 0.95.

An exact copy has hash distance 0. The earlier rule "identical 8x8 average hash" was dropped: on this dataset it matched 33 pairs of clearly different images (12 of them one tumor and one no-tumor), which merged unrelated images and distorted the stratified split.

Duplicates are linked transitively into groups, and each group stays in one split, stratified by class. After splitting, training audits every pair across splits and refuses to continue if any duplicate crosses; the checkpoint records the result.

The thresholds were set from the distances between real images in the 253-image dataset, not from model scores:
- pairs at 0–11 bits had pixel correlation ≥ 0.935 (copies);
- pairs at 23+ bits had correlation ≤ 0.83 (different images);
- one shifted copy at 39 bits is caught by the correlation rule.

The earlier exact-hash-only split let 2–3 test images keep a near-copy in the training set. Results from checkpoints made before this change are therefore not comparable with new ones.

Limitation: different slices from the same patient are not detected (the dataset has no patient IDs), and heavily cropped copies can escape both rules. Flat (constant) images are not grouped.

## Comparing configurations

```bash
python -m brain_tumor.experiments --data_dir data --out_dir experiments --seeds 0 1 2
python -m brain_tumor.experiments --data_dir data --out_dir experiments --seeds 0 1 2 --evaluate_test
```

This trains each configuration (`baseline_full`, `staged`, `pad_resize`, `conservative_aug`, `combined`) with every seed on one fixed split (`--split_seed 42`). It writes `experiments/summary.json` with validation loss, accuracy, tumor recall and missed tumors (mean ± std) and selects the configuration with the lowest mean validation loss. Only with `--evaluate_test` are the selected configuration and the baseline then evaluated on the test split. The test results are reported, never used to choose.

## Results — v0.1

> These results come from a small public dataset and are not clinical evidence. The disclaimer at the top applies.

**Setup**
- Dataset: 253 brain MRI images (155 tumor, 98 no tumor) from the public Kaggle "Brain MRI Images for Brain Tumor Detection" set.
- Split: duplicate-aware and stratified (`--split_seed 42`): 174 train, 39 validation, 40 test (23 tumor, 17 no tumor). No exact or near-duplicate pair crosses splits.
- Model: pretrained ResNet-18.
- Each configuration was trained with seeds 0, 1 and 2 using `python -m brain_tumor.experiments`.
- The configuration was selected by **mean validation loss only**, recorded before the test set was evaluated.

**Validation (mean ± std over 3 seeds)**

| Configuration | Val loss | Val accuracy | Val tumor recall | Missed tumors |
|---|---|---|---|---|
| **baseline_full** (full fine-tuning, stretch, current augmentation), selected | **0.242 ± 0.038** | 0.897 ± 0.026 | 0.931 ± 0.064 | 1.67 ± 1.53 |
| pad_resize (aspect-preserving resize) | 0.267 ± 0.040 | 0.906 ± 0.015 | 0.931 ± 0.024 | 1.67 ± 0.58 |
| conservative_aug (rotation ±5°, flip only) | 0.368 ± 0.028 | 0.855 ± 0.030 | 0.986 ± 0.024 | 0.33 ± 0.58 |
| combined (staged + pad + conservative) | 0.374 ± 0.045 | 0.838 ± 0.039 | 0.889 ± 0.048 | 2.67 ± 1.15 |
| staged (frozen backbone → layer4 fine-tuning) | 0.402 ± 0.057 | 0.838 ± 0.053 | 0.889 ± 0.064 | 2.67 ± 1.53 |

**Held-out test, selected configuration (40 images)**

| Seed | Accuracy | Tumor recall | Tumor precision | Missed tumors | False alarms |
|---|---|---|---|---|---|
| 0 | 87.5% | 82.6% | 95.0% | 4 of 23 | 1 of 17 |
| 1 | 90.0% | 87.0% | 95.2% | 3 of 23 | 1 of 17 |
| 2 | 95.0% | 95.7% | 95.7% | 1 of 23 | 1 of 17 |
| **Mean ± std** | **90.8% ± 3.8%** | **88.4% ± 6.6%** | **95.3% ± 0.3%** | **2.7** | **1** |

**Takeaways**
- Full fine-tuning beat staged transfer learning (validation loss 0.24 vs 0.40, and more missed tumors with staged). Training only `layer4` and the head did not adapt ImageNet features to MRI as well.
- Aspect-preserving padding made no measurable difference compared with stretching.
- The milder augmentation gave the best validation tumor recall (0.33 missed tumors on average) but a higher validation loss. It is a recall/accuracy trade-off and was not selected under the pre-declared validation-loss rule.
- The best single seed reached 95% test accuracy, but the mean over seeds is about 91% ± 4%. With 40 test images, one image moves accuracy by 2.5 points.
- Earlier figures (92.3% and 87.2%) came from a split where 2–3 test images had a near-copy in the training set, so they are not comparable with these.

Reproduce with:

```bash
python -m brain_tumor.experiments --data_dir data --out_dir experiments/run1 --seeds 0 1 2 --evaluate_test
```

## Tests

```bash
python -m pytest
```

Tests run on CPU with synthetic images and no network.
