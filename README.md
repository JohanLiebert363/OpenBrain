# Brain MRI Tumor Classifier

Fine-tunes a pretrained ResNet (18, 34 or 50) to classify brain MRI slices as tumor / no tumor. Includes honest evaluation (confidence intervals, calibration, duplicate-aware splits, cross-validation), Grad-CAM heatmaps, ensembles, batch prediction, model export and a local web demo.

> **Disclaimer: this is not a medical device and is not for diagnosis.**
> It is a research and education project. Do not use its output for any clinical or health decision.


<img width="400" height="400" alt="image" src="https://github.com/user-attachments/assets/ab321cbc-b679-463c-ae65-7b4d3fae8d69" /> <img width="1000" height="400" alt="image" src="https://github.com/user-attachments/assets/fb08abe7-e0f2-4039-8caf-c232836186ea" />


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

Both folders must exist and contain at least one valid image. Any image format Pillow can read works (RGB, RGBA, grayscale, 16-bit, signed or float; any size). Non-negative high-bit-depth images are scaled by their maximum; images with negative values are min-max scaled. Transparent pixels become black. Images are converted to grayscale, resized to 224x224 (stretched by default, or aspect-preserving with black padding via `--resize pad`) and replicated to 3 channels. Non-image or corrupt files are skipped with a warning.

## Terminal app

A [rich](https://github.com/Textualize/rich) terminal UI for scoring images with a trained checkpoint:

```bash
python -m brain_tumor                                # interactive shell: type or drag in a file/folder
python -m brain_tumor scan path/to/image_or_folder   # one-shot scan with a results table
python -m brain_tumor scan scans/ --csv out.csv --cam cams/   # also save a CSV and Grad-CAM overlays
python -m brain_tumor models                         # list checkpoints
```

The default model is `checkpoints/mix_clean.pt` if it exists. `--model NAME` picks another checkpoint, `--threshold` overrides its decision threshold and `--tta` averages each image with its flipped copy. Checkpoints trained on brain-cropped images are recognised automatically, and the same crop (`brain_tumor.standardize`) is then applied to every input. `--crop` or `--no-crop` overrides this. In the shell, `:model NAME`, `:models`, `:cam` (opens the Grad-CAM heatmap of the last image, plus the tumor outline when there is one), `:crop on|off`, `:tta on|off`, `ls`, `cd`, `help` and `quit` are available. Every run shows the "not a medical device" disclaimer. The web demo (`python -m brain_tumor.app`) uses the same pipeline (`brain_tumor/analyzer.py`).

## Verdicts: calibration, "not a brain MRI" check and tumor type

Each image gets one of four verdicts: **TUMOR**, **NO TUMOR**, **UNSURE** (calibrated P(tumor) between 0.2 and 0.8) or **NOT A BRAIN MRI?**. For TUMOR, the likely tumor type is also shown.

- **Calibration** (`brain_tumor/trust.py`): temperature scaling fitted on the validation split. For `mix_clean.pt`, T = 1.97, so the raw scores were about twice too confident.
- **"Not a brain MRI" check:** Mahalanobis distance of the model's 512-d penultimate features to the training images. The cut-off is the 99.5% quantile of validation distances.
- **Storage:** calibration and the check are stored beside the checkpoint as `<name>.trust.npz`, and the checkpoint itself is not changed. To fit them:
  ```bash
  python -m brain_tumor.trust fit --checkpoint checkpoints/mix_clean.pt --data_dir data_mix_clean
  ```
  `data_mix_clean` is already cropped. Add `--crop` only for folders of raw images.
- **Tumor type** (`brain_tumor/subtype.py`): a separate glioma / meningioma / pituitary ResNet-18 trained on the cropped figshare + SARTAJ images with the same leak-free joint split. It is saved as `checkpoints/subtype_clean.pt` and found automatically beside the main checkpoint. A 4-class model was avoided on purpose: almost all no-tumor images come from one source (Br35H), so it could learn the source.
  ```bash
  python -m brain_tumor.subtype --out checkpoints/subtype_clean.pt
  ```

Results (`mix_clean.pt`, held-out test split, 1,213 images):

| | value |
|---|---|
| ECE before → after calibration | 0.011 → 0.009 |
| marked UNSURE | 1.6% |
| errors overall → errors among confident answers | 15 → 8 |
| real test MRIs flagged "not a brain MRI" | 1.1% (≈0.5% expected from the cut-off) |

The tumor-type model reaches 98.3% accuracy on its own held-out split of 723 images. Recall is 0.969 for glioma, 0.990 for meningioma and 0.992 for pituitary.

The "not a brain MRI" verdict combines two checks:
- **Feature check** (trust sidecar): the model's internal features are far from those of training MRIs.
- **Colour check** (always on): more than 10% of pixels are clearly coloured, i.e. max(R,G,B) − min(R,G,B) > 30. Brain MRIs are grayscale. In the 8,077 training images and 1,505 PMRAM scans, the most colourful image reaches 4.5% (JPEG tinting), so the colour check flags none of them. The cut-off was chosen from those MRIs, not from the photos below.

Results on images the model never saw (data/external/ood, `outputs/ood_check_colour.log`):

| set | feature check | colour check | either (verdict) |
|---|---|---|---|
| chest X-rays (hf-vision/chest-xray-pneumonia, 300) | 299 | 0 | 299 / 300 |
| charts (training plots, 26) | 26 | 6 | 26 / 26 |
| noise (50) | 50 | 0 | 50 / 50 |
| small photos (CIFAR-10 test, 32 px, 300) | 230 | 256 | **291 / 300** |

The check is a filter, not a guarantee. Grayscale or nearly gray photos can still pass (9 of 300 here), and unusual real MRIs can be flagged.

## Tumor outline

When the verdict is TUMOR and `checkpoints/seg_clean.pt` sits beside the main checkpoint, an outline model marks the tumor's pixels. The terminal app reports the area ("outline 1.5% of image"), and `:cam` adds an outline panel. The web demo shows the outline in red. The area is a share of the image, not mm², because the pixel size of an uploaded image is unknown.

The model (`brain_tumor/segment.py`) is a U-Net with a pretrained ResNet-18 encoder, at 256 × 256. It was trained on the figshare dataset of Cheng et al. (CC BY 4.0): 3,064 T1 contrast-enhanced slices from 233 patients, each with a hand-drawn tumor mask. The data came from the Hugging Face mirror `MedOtter/Figshare_Brain_Tumor`, because figshare refuses automated downloads. Splits use the dataset's patient-level folds, so no patient is in two splits:
- **Test:** fold 1, 45 patients and 542 slices, never used for training or tuning.
- **Validation:** fold 2, used for early stopping and to pick the mask threshold.
- **Training:** folds 3–5.

```bash
python scripts/import_figshare_masks.py D:/OpenBrainData/figshare_hf D:/OpenBrainData/figshare_seg
python -m brain_tumor.segment --data D:/OpenBrainData/figshare_seg --out checkpoints/seg_clean.pt
```

Results on the 45 held-out patients (`checkpoints/seg_clean_report.json`). Dice is the overlap with the hand-drawn mask (1 = perfect). "Found" means Dice ≥ 0.1.

| | slices | Dice mean | Dice median | found |
|---|---|---|---|---|
| all | 542 | 0.80 | 0.89 | 96.1% |
| meningioma | 112 | 0.90 | 0.93 | 99.1% |
| pituitary | 185 | 0.88 | 0.92 | 98.9% |
| glioma | 245 | 0.69 | 0.81 | 92.7% |

Limits:
- **Unchecked beyond figshare.** The outline has been tested only on figshare slices: one MRI sequence (T1 with contrast) from two hospitals. PMRAM and Br35H have no masks, so its accuracy elsewhere is unknown.
- **Never trained on healthy scans.** It runs only after a TUMOR verdict, so a wrong TUMOR verdict still gets an outline.
- **Size is measured at 256 px.** Dice is computed at the model's 256 × 256 input size, and very small tumors lose detail there.
- **The other models' tests are not clean here.** The tumor / no-tumor and tumor-type models were trained on figshare images too, possibly from these test patients (the Kaggle copies carry no patient IDs). Only the outline model's test is patient-clean.

## External test: PMRAM

PMRAM ([Mendeley 10.17632/m7w55sw88b](https://data.mendeley.com/datasets/m7w55sw88b)) is described as MRIs from hospitals in Bangladesh. It was taken from the Hugging Face mirror `BTX24/pmram-bangladeshi-brain-cancer-mri-dataset-raw`: 1,505 raw images, while the Mendeley page lists 1,600. Nothing was trained or tuned on it.
```bash
python scripts/import_pmram.py data/external/pmram_hf data/external/pmram
python scripts/external_eval.py      # -> outputs/external_pmram/summary.json
```

**878 of the 1,505 images have a near-duplicate in our training pool, so most of the dataset is not new.** 753 of these are essentially exact copies (dHash distance ≤ 2 and correlation ≥ 0.99), always with the same label:
- all 373 pituitary images (copies of figshare/SARTAJ)
- 285 of 396 no-tumor images (copies of Br35H)
- 207 of 373 glioma images
- 11 of 363 meningioma images

PMRAM is therefore at least partly repackaged public data. The remaining 627 images (352 meningioma, 166 glioma, 109 no tumor; no pituitary) have no near-duplicate in our pool. They may still come from other public sets, and duplicates that were edited (rotated, re-cropped) would not be caught. Treat this as a *weak* external test.

On those 627 images:

| | `mix_clean` (cropped) | `mix_raw_joint` (raw) |
|---|---|---|
| accuracy | 0.987 | 0.974 |
| sensitivity | 0.985 (510/518; 95% CI 0.970–0.992) | 0.969 (502/518) |
| specificity | 1.000 (109/109; 95% CI 0.966–1.000) | 1.000 (109/109) |
| ROC AUC | 0.9995 | 0.9999 |

Further results for `mix_clean`:
- **Verdicts:** 500 TUMOR, 108 NO TUMOR, 17 UNSURE and 2 NOT A BRAIN MRI. The 608 confident verdicts were 99.8% correct.
- **Calibration:** it did *not* transfer. ECE got slightly worse on PMRAM (0.016 → 0.025).
- **Tumor type:** 97.1% accuracy on the 518 tumors (glioma recall 0.92: 13 called meningioma; meningioma recall 0.99).

Only 109 no-tumor images could be tested, so the specificity interval is wide.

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
- `--arch resnet18` (default), `resnet34` or `resnet50`. The arch is stored in the checkpoint, and every other command rebuilds the same network from it. `--strategy staged` works with every arch.
- `--threshold_strategy` picks the decision threshold on P(tumor) **on the validation split only**, from the best checkpoint's probabilities, and stores it in the checkpoint. Every other command applies it.

  | `--threshold_strategy` | threshold |
  |---|---|
  | `fixed` (default) | 0.5 |
  | `target_recall` | the highest threshold whose validation tumor recall is at least `--target_recall` (default 0.95), so the fewest false alarms at that recall |
  | `youden` | maximises TPR − FPR on validation (ties: higher threshold) |

  The validation split holds only about 39 images, so a tuned threshold is noisy: one tumor more or less moves recall by several points. Expect test recall below the target, and confirm with cross-validation.

Training and validation loss are the class-weighted mean over the whole split, so they no longer depend on the batch size (see the v0.2 note under Results).

Writes, next to `--out`:
- the checkpoint, holding the best weights, the exact split (train, val and test file lists), and the complete experiment configuration (strategy, resize, augmentation, learning rates, seeds, duplicate thresholds and the leakage-audit result);
- `best_history.json`, with the stage, train/val loss and accuracy, validation tumor recall, missed tumors, and learning rates for each epoch;
- `best_curves.png`, the loss and accuracy curves.

The test split is only stored, never loaded during training. Weight updates use the train split; checkpoint selection, learning-rate scheduling and early stopping use only the validation split.

Evaluate on the checkpoint's held-out test split:

```bash
python -m brain_tumor.evaluate --checkpoint checkpoints/best.pt --data_dir data
python -m brain_tumor.evaluate --checkpoint checkpoints/best.pt --data_dir data --tta --per_image_csv outputs/test_predictions.csv
```

A slice counts as tumor when P(tumor) ≥ threshold. The threshold is the one stored in the checkpoint (0.5 for older checkpoints). At 0.5 this is the old argmax rule, except that an exact 50/50 tie now counts as tumor.
- `--threshold 0.3` overrides the checkpoint's threshold.
- `--tta` averages P(tumor) over each image and its left-right flip.
- `--n_boot 2000` sets the number of bootstrap resamples for confidence intervals (`0` turns the bootstrap off).
- `--json path` writes every number to this file (default `<checkpoint>_metrics.json`).
- `--per_image_csv path` writes `path,label,prob,pred` for every test image: missed tumors first, then false alarms.

The report prints the confusion matrix, the missed tumors (most confidently missed first), and recall, precision, specificity, NPV, accuracy and F1, each with a 95% Wilson and a 95% bootstrap interval. It also prints ROC AUC, PR AUC, Brier score and calibration error. It saves `best_confusion_matrix.png`, `best_roc.png`, `best_pr.png`, `best_calibration.png` and `best_metrics.json` next to the checkpoint. Use the same `--data_dir` as in training.

Grad-CAM heatmap for one image:

```bash
python -m brain_tumor.gradcam --image data/tumor/example.png --checkpoint checkpoints/best.pt --out outputs/example_overlay.png
python -m brain_tumor.gradcam --image data/tumor/example.png --checkpoint checkpoints/best.pt --out outputs/example_pair.png --side_by_side
```

Writes the image with the tumor-class heatmap overlaid. The arch, resize mode and decision threshold come from the checkpoint. The title shows the predicted class, P(tumor) and the threshold. `--side_by_side` puts the original image next to the overlay. Grad-CAM runs on the plain image, without test-time augmentation. The heatmap shows where the model looked, not proof that it looked at the right thing.

Batch prediction for one image or a folder (no labels needed):

```bash
python -m brain_tumor.predict --checkpoint checkpoints/best.pt --input scans/ --out_csv outputs/predictions.csv
```

Folders are searched recursively, in sorted order. Hidden files are ignored and unreadable files are skipped with a warning. It prints P(tumor) and the predicted class for each image. `--out_csv` also writes `path, tumor_prob, prediction, threshold, disclaimer`. Options: `--threshold` (default: the checkpoint's), `--tta` and `--batch_size` (default 32).

## Reading the metrics
<img width="400" height="400" alt="image" src="https://github.com/user-attachments/assets/ae283b34-03dc-4f87-a680-63fb57315f8b" />


The confusion matrix has true classes as rows and predicted classes as columns, ordered `no_tumor`, `tumor`:

|                 | pred no_tumor   | pred tumor      |
|-----------------|-----------------|-----------------|
| **true no_tumor** | true negative   | false positive  |
| **true tumor**    | false negative (missed tumor) | true positive |

- **Tumor recall** = TP / (TP + FN): the share of real tumors found. This matters most, because a missed tumor is the costly error.
- **Tumor precision** = TP / (TP + FP): of the slices flagged as tumor, how many really are. Raising recall usually costs precision (more false alarms), so read the two together.
- **Accuracy** can mislead when classes are imbalanced: predicting "no tumor" for everything scores high accuracy with zero recall. Training uses class-weighted loss computed from the train split only, but always check recall.
- **Specificity** = TN / (TN + FP): the share of healthy scans correctly cleared. **NPV** = TN / (TN + FN): when the model says "no tumor", how often that is true. **F1** is the harmonic mean of recall and precision.
- **ROC AUC** is the chance that a random tumor slice gets a higher P(tumor) than a random healthy one (0.5 = guessing, 1.0 = perfect ranking). It does not depend on the threshold. **PR AUC** (average precision) summarises precision against recall; compare it with the tumor prevalence (the dashed line), not with 0.5. Both are "n/a" when the test set holds only one class.
- **Confidence intervals.** Every proportion gets two 95% intervals. **Wilson** is a closed formula that stays honest for small counts and at 0% or 100%. **Bootstrap** resamples the test images with replacement 2000 times (seed 0, so it is reproducible) and also covers AUC and F1. Resamples where a metric is undefined are skipped, and the report says how many were used. On small sets the bootstrap is too narrow (with 100% recall every resample gives [1.000, 1.000]), so trust Wilson for proportions there. Overlapping intervals mean two runs cannot be told apart on this test set.
- **Calibration** asks whether "P(tumor) = 0.8" really means a tumor 80% of the time. **Brier score** = mean (P(tumor) − label)², 0 is perfect. **ECE** sorts predictions into 10 equal-width probability bins and averages the gap between the observed tumor rate and the mean predicted probability, weighted by bin size. The reliability diagram plots the bins against the diagonal; points under it mean the model is over-confident about tumor. With small test sets most bins hold a handful of images, so read ECE as rough.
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

Limitation: different slices from the same patient are not detected (the dataset has no patient IDs), and heavily cropped copies can escape both rules. Copies that differ in framing, borders or background can escape too: on the mixed dataset, brain cropping exposed 462 such pairs (see *Brain cropping and shortcut audit*). Flat (constant) images are not grouped.

## Brain cropping and shortcut audit

When tumor and no-tumor images come from different collections, a model can learn *which collection* an image came from (its size, borders, background, file encoding) instead of anything about the brain. Two tools address this.

**Standardise** every image: crop to the head, pad to a square, resize, and save with one encoding. The originals are only read.

```bash
python -m brain_tumor.standardize --src data_mix --dst data_mix_clean
```

Per image: load as 8-bit grayscale; estimate the background from the image border (black or white); the head is everything that differs from it by more than an Otsu threshold, opened to cut thin text, largest region kept, thin scalp/skull lines within 8% of the image size taken back, holes filled, a safety band kept where pixels still differ from the background. Everything outside is set to black, the image is cropped to the head plus a 1% margin, padded to a centred square, resized to 224x224 and saved as RGB PNG (three equal channels, no metadata). If the head cannot be segmented, the whole image is used (`status=fallback`); unreadable files are `failed` and skipped. `data_mix_clean/manifest.csv` records source, class, label, status, original size/format/mode, background level, mask area and crop box per image. Outputs are named `<original name>.png`, so `x.jpg` and `x.png` cannot collide. No current source provides patient IDs (`patient_id` is empty).

**Audit** a dataset for non-anatomical shortcuts:

```bash
python -m brain_tumor.audit --data_dir data_mix --json outputs/audit.json --md outputs/audit.md
```

It reports size, format and mode distributions and background/foreground statistics per source and class, duplicate groups, source/class association (Cramer's V), and *no-anatomy baselines*: a gradient-boosted classifier on one feature family at a time (file geometry, head box geometry, encoding, background), scored by 5-fold out-of-fold ROC AUC with duplicate groups kept in one fold, on all images and within each source that has both classes. An AUC near 0.5 means that family carries no label information. After resizing, file geometry is constant and scores exactly 0.5; that is flagged `(constant)` and is no evidence.

**Per-source metrics** from evaluate's per-image CSV (sources are the folder after the class folder; one-class sources get recall only and are marked as giving no binary evidence):

```bash
python -m brain_tumor.source_eval --csv outputs/test_predictions.csv
```

**Mixed-data experiment (Dec 2026).** `data_mix` = the 7,023-image Kaggle "Brain Tumor MRI Dataset" mirror (figshare/SARTAJ tumors, Br35H no-tumor) + 801 Br35H tumor images + the original 253, 8,077 images. All 8,077 standardised with status `ok` (0 fallbacks, 0 failures); originals verified unchanged by SHA-256. Findings:
- File geometry predicted the label at AUC 0.978 (0.985 within Br35H); file encoding at 0.981 (1.000 within Br35H). After standardising, geometry is constant and encoding within Br35H falls to 0.53 on the test split.
- Signals that remain after standardising: head box geometry (0.88 overall, 0.81 within Br35H on the test split) and the head-in-square statistics the "background" family captures (0.91 / 0.77), plus foreground brightness (single-feature AUC 0.77 within Br35H). These may reflect view plane or MRI sequence differences between how the classes were collected; preprocessing cannot separate that from anatomy.
- **Duplicate leakage in the old split.** The split stored in `checkpoints/mix_full.pt` was made with the raw-image duplicate check above. On the cropped images, 462 pairs that it had put in different splits turned out to be near duplicates (all 462 with the same label; 206 of them train/test, 235 train/val, 21 val/test): copies that differed only in framing, borders or background, which the raw-image check misses. `mix_full`'s test scores are therefore not leak-free. The comparison below uses a new split (`scripts/joint_split.py`) that groups images that are near duplicates in either the raw or the cropped version.
- Same split, same settings, test 1,213 images: raw-image model accuracy 0.990, AUC 0.999, 5 tumors missed, 7 false alarms; cleaned-image model 0.988, 0.998, 9 missed, 6 false alarms (Wilson intervals overlap throughout). Within Br35H (453 images, both classes): AUC 0.999 vs 0.998. The raw model run on cleaned images misses 12 instead of 1 Br35H tumors, so it used cues that cleaning removes (or is hurt by the changed look). No independent external test set exists, so better generalisation is not shown.

`scripts/` holds the one-off steps of the mixed-data experiment: `build_mix.py` (assemble `data_mix/<class>/<source>/`), `joint_split.py` (one split for raw and cleaned images, grouping images that are near duplicates in either version, then training on it) and `compare_models.py` (same evaluation for both models, per-source tables, no-anatomy baselines on the split, and the raw model run on the cleaned images).

## Comparing configurations

```bash
python -m brain_tumor.experiments --data_dir data --out_dir experiments --seeds 0 1 2
python -m brain_tumor.experiments --data_dir data --out_dir experiments --seeds 0 1 2 --evaluate_test
```

This trains each configuration (`baseline_full`, `staged`, `pad_resize`, `conservative_aug`, `combined`) with every seed on one fixed split (`--split_seed 42`). It writes `experiments/summary.json` with validation loss, accuracy, tumor recall and missed tumors (mean ± std) and selects the configuration with the lowest mean validation loss. Only with `--evaluate_test` are the selected configuration and the baseline then evaluated on the test split. The test results are reported, never used to choose.

## Cross-validation

```bash
python -m brain_tumor.cv --data_dir data --out_dir runs/cv --folds 5 --seed 42 \
    --arch resnet18 --strategy full --threshold_strategy youden
```

Gives steadier model-selection estimates than one validation split.
- Near-duplicate groups never span folds, and folds are stratified by class at group level.
- Each fold is held out once. An inner validation split (15%, group-aware) is carved from the remaining folds for early stopping, learning-rate scheduling and threshold tuning. The held-out fold is never seen during training.
- Writes per-fold and mean ± std (sample) loss (unweighted cross-entropy), accuracy, tumor recall, precision and ROC AUC to `runs/cv/cv_summary.json`, and each fold's checkpoint to `runs/cv/fold<k>/best.pt`.
- Accepts the main training options (`--arch --strategy --resize --augment --epochs --batch_size --lr --patience --weight_decay --head_epochs --head_lr --backbone_lr --no_pretrained --threshold_strategy --target_recall`). `--folds` must be at least 2 and at most the number of near-duplicate groups per class.
- It costs about k normal training runs. Use it to compare configurations, not in place of the one-time held-out test evaluation: CV runs over the whole `data_dir`, so take any test score from a separate `train.py` split.

## Ensembles

```bash
python -m brain_tumor.ensemble --checkpoints runs/s0.pt runs/s1.pt runs/s2.pt --data_dir data
python -m brain_tumor.ensemble --checkpoints runs/s0.pt runs/s1.pt --data_dir data --tta --json outputs/ensemble.json
```

Averages P(tumor) over two or more checkpoints on their shared held-out test split. Each member uses its own arch and resize mode, so members may differ.
- **Same split required.** Every checkpoint must store the identical test split (and validation split, where stored); otherwise the command refuses. With different splits, one member's training images could be another member's test images, which would inflate the score. Train members with the same `--split_seed` and data, and vary `--seed`, `--arch`, `--resize` and so on.
- **One threshold.** `--threshold` (default 0.5) applies to the ensemble and to every member, so they are compared at the same operating point. Per-member tuned thresholds are shown but not used.
- **Does it help?** The report lists accuracy, tumor recall, precision, ROC AUC, missed tumors and false alarms for the ensemble and for each member. `--json` also saves per-image probabilities.

Choose members and settings on validation results, not on these test numbers.

## DICOM files

Scanner files (`.dcm`, or files without an extension that start with the DICOM marker, as on scanner CDs) are read by `brain_tumor/dicom.py` everywhere a path is accepted: the terminal app, `predict`, and the in-browser demo. Install `pydicom` (and `pylibjpeg` with its plugins for compressed files), see `requirements-extra.txt`. One slice becomes an 8-bit grayscale image like this:

1. stored values times `RescaleSlope`, plus `RescaleIntercept`;
2. the file's first display window (`WindowCenter` / `WindowWidth`, with `VOILUTFunction` LINEAR, LINEAR_EXACT or SIGMOID as in the DICOM standard), or, when the file has none, the slice's own darkest-to-brightest range;
3. inverted for `MONOCHROME1`, rounded and clipped to 0–255.

A multi-frame file gives its middle frame. Patient fields are never read into results.

The models were trained on PNG and JPG exports, whose contrast was chosen by whoever exported them. A DICOM file's own window can look different, so results on DICOM input have **not been validated**: treat them with extra caution.

The browser reads DICOM itself (`web/js/dicom.js`): uncompressed (implicit/explicit VR, little and big endian), deflated, RLE, JPEG lossless, JPEG-LS and JPEG 2000 files, plus 8-bit JPEG baseline through the browser's own decoder. The JPEG-LS, JPEG 2000 and JPEG lossless decoders are downloaded from jsDelivr only when such a file is opened. On pydicom's test files plus ten from pydicom-data (`scripts/web_dicom_refs.py`, `web/test/dicom.test.mjs`), all 49 files both sides can read give pixel-identical grayscale, and both refuse the same unreadable ones. The 15 JPEG baseline files depend on the browser's decoder and were checked in Firefox: 12 are within 2 grey levels of Python. Two RGB secondary captures stored without the JPEG colour transform differ by up to 76, because the browser and libjpeg disagree on their colours; scanner MRIs are grayscale and not affected. One 12-bit JPEG (extended) file is refused with a message.

## In-browser demo (public)

**Live:** https://huggingface.co/spaces/denziii/openbrain-demo. It is a static page; the models run in the visitor's browser with ONNX Runtime Web, so images are never uploaded. It is not a medical device.

The browser version (`web/`) is the same pipeline as `brain_tumor/analyzer.py`:
- **Folded into the ONNX models** (`brain_tumor/web_export.py`): calibration, the "not a brain MRI" feature check and Grad-CAM. For a ResNet ending in average pooling and one linear layer, Grad-CAM's channel weights are exactly `fc.weight[1] / (H·W)`, so no gradients are needed. The tests check this against `brain_tumor.gradcam`.
- **Ported to JavaScript** (`web/js/pipeline.js`): grayscale loading, the brain crop, Pillow's resize and the outline upscaling, with the libraries' exact arithmetic. That includes Pillow's fixed-point filters and its pass order, scipy's Gaussian summation order and border rules, and Python's half-to-even `round`.

```bash
python -m brain_tumor.web_export --out web/models                       # ONNX models + meta.json
python scripts/web_parity_refs.py --out D:/OpenBrainData/web_parity     # Python references, 300 images
cd web && npm test                                                      # parity test (needs onnxruntime-node, see web/package.json)
python scripts/deploy_space.py --repo USER/openbrain-demo                # static Hugging Face Space
```

Parity on 300 images: MRIs from every source including the largest, PMRAM, figshare, chest X-rays, charts, photos and noise.
- **Identical:** verdicts and tumor types on all 300; brain crops pixel for pixel on all 300.
- **Probabilities and MRI-check distances:** within 0.00001.
- **Grad-CAM:** within 0.00003.
- **Outlines:** overlap the Python ones by at least 0.99999.

The colour check samples large images on a grid, while Python shrinks them first. Its values can therefore differ slightly, but the 10% cut-off is far from every real MRI. 16-bit grayscale PNGs are decoded by the page itself and scaled like the Python loader, because browsers would cut them to 8 bits.

## Export and web demo

> **Disclaimer: this is not a medical device and is not for diagnosis.** Every output below repeats this.

```bash
python -m brain_tumor.export --checkpoint checkpoints/best.pt --out exported/model.pt2                 # torch.export (recommended)
python -m brain_tumor.export --checkpoint checkpoints/best.pt --out exported/model.ts                  # TorchScript
python -m brain_tumor.export --checkpoint checkpoints/best.pt --out exported/model.onnx --format onnx  # needs extras
```

The exported model takes a normalized float32 tensor `(N, 3, 224, 224)` and returns softmax probabilities `(N, 2)`, ordered `no_tumor`, `tumor`. A sidecar `<out>.json` records the preprocessing (resize mode, ImageNet mean/std), the decision threshold, the class names and the disclaimer. Every export is reloaded and checked against the PyTorch model (outputs must agree within 1e-5); ONNX is checked only when `onnxruntime` is installed. TorchScript is deprecated in recent PyTorch, and on Python 3.14 this project reaches it through private torch functions, so prefer `.pt2` (`torch.export.load(path).module()`).

Local web demo:

```bash
pip install -r requirements-extra.txt
python -m brain_tumor.app --checkpoint checkpoints/best.pt   # http://127.0.0.1:7860
```

Upload an MRI slice to see P(tumor), the predicted class (using the checkpoint's threshold) and a Grad-CAM overlay. The server listens only on this machine (`--host 127.0.0.1`, `--port 7860`); a public link is created only with `--share`.

`requirements-extra.txt` holds the optional packages: `gradio` for the demo, and `onnx`, `onnxscript` and `onnxruntime` for ONNX export. Nothing else needs them.

## Results — v0.1

> **v0.2 note.** v0.1 averaged the class-weighted loss per batch, so its loss values depended on batch size and composition. v0.2 uses the true weighted mean over each split, which can change the chosen best epoch. Signed/float and transparent images are now loaded correctly (the v0.1 dataset had none). The v0.1 numbers below have not been re-run, so their loss values are not directly comparable with v0.2 runs.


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
