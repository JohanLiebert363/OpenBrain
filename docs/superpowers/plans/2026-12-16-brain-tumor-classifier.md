# Brain MRI Tumor Classifier Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A PyTorch pipeline that fine-tunes a pretrained ResNet-18 to classify brain MRI slices as tumor / no tumor, with honest evaluation and Grad-CAM heatmaps.

**Architecture:** Small flat package of focused modules (data, model, train, evaluate, gradcam) driven by command-line scripts. Data is an `ImageFolder`-style directory (`tumor/`, `no_tumor/`); splitting groups near-duplicate images by perceptual hash so they never straddle train and test.

**Tech Stack:** Python 3, PyTorch, torchvision, Pillow, NumPy, scikit-learn (metrics), matplotlib, pytest.

**Spec:** `/home/claude/brain-tumor-classifier/design.md`

## Global Constraints

- Model: torchvision ResNet-18 with ImageNet weights, final layer replaced by 2 outputs (class 0 = `no_tumor`, class 1 = `tumor`).
- Input: 224x224, grayscale replicated to 3 channels, ImageNet normalization.
- Augmentation: light only (small rotation, horizontal flip); none on val/test.
- Optimizer AdamW; class-weighted cross-entropy when classes are imbalanced; fixed random seed.
- Evaluation must report confusion matrix, recall and precision for the tumor class (not accuracy alone).
- README states: not a medical device, not for diagnosis.
- Tests must run on CPU, with no network and no real dataset (synthetic images; `weights=None` in tests).

## Review Focus

- Near-duplicate images (same slice, re-saved or resized) must land in one split only: test that duplicates share a split.
- Empty class folder or missing dataset path: clear error message, not a stack trace from deep inside torch.
- Non-image or corrupt files in the dataset folder: skipped with a warning, not a crash.
- Images that are RGB, RGBA or 16-bit grayscale, and non-square sizes: all load to a `3x224x224` tensor.
- Heavily imbalanced classes: class weights computed from train split only, and recall still reported.

---

### Task 1: Data loading and duplicate-aware split

**Files:**
- Create: `brain_tumor/__init__.py`, `brain_tumor/data.py`, `tests/conftest.py`, `tests/test_data.py`, `requirements.txt`

**Interfaces:**
- Produces:
  - `build_transforms(train: bool) -> torchvision.transforms.Compose`
  - `scan_dataset(root: str) -> list[tuple[str, int]]` (path, label; skips corrupt files with a warning; raises `ValueError` with a clear message if `root` is missing or a class folder is empty)
  - `split_dataset(items: list[tuple[str, int]], val_frac: float, test_frac: float, seed: int) -> tuple[list, list, list]` (train, val, test; images with equal average-hash grouped into the same split)
  - `class MRIDataset(torch.utils.data.Dataset)`: `__init__(items, transform)`, returns `(tensor[3,224,224], label)`
  - `class_weights(items) -> torch.Tensor` (length 2, from the given items only)

- [ ] **Step 1: Write failing tests** in `tests/test_data.py`, using a `conftest.py` fixture that writes synthetic PNGs into `tmp_path/tumor` and `tmp_path/no_tumor`. Tests: `test_scan_skips_corrupt_file`, `test_scan_missing_root_raises_valueerror`, `test_scan_empty_class_folder_raises_valueerror`, `test_split_keeps_duplicates_together` (a copy and a resized copy of one image end up in the same split), `test_split_sizes_roughly_match_fractions`, `test_dataset_returns_3x224x224_for_rgb_rgba_16bit_and_nonsquare`, `test_class_weights_use_only_given_items`.
- [ ] **Step 2: Run** `pytest tests/test_data.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement `data.py`** per the interfaces above. Duplicate grouping: 8x8 average hash via Pillow and NumPy, group by identical hash, then split whole groups.
- [ ] **Step 4: Run** `pytest tests/test_data.py -v`. Expected: all PASS.
- [ ] **Step 5: Commit** (`git init` first if needed): `git add -A && git commit -m "add data loading and duplicate-aware split"`

### Task 2: Model

**Files:**
- Create: `brain_tumor/model.py`, `tests/test_model.py`

**Interfaces:**
- Produces: `build_model(pretrained: bool = True) -> torch.nn.Module` (ResNet-18, 2-output head); `Module.layer4` remains accessible for Grad-CAM.

- [ ] **Step 1: Write failing tests:** `test_output_shape_is_batch_by_2` (input `4x3x224x224` with `pretrained=False`), `test_head_has_two_outputs`.
- [ ] **Step 2: Run** `pytest tests/test_model.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `build_model`** using `torchvision.models.resnet18`, replacing `fc`.
- [ ] **Step 4: Run** `pytest tests/test_model.py -v`. Expected: PASS.
- [ ] **Step 5: Commit:** `git add -A && git commit -m "add resnet18 model"`

### Task 3: Training script

**Files:**
- Create: `brain_tumor/train.py`, `tests/test_train.py`

**Interfaces:**
- Consumes: `scan_dataset`, `split_dataset`, `MRIDataset`, `build_transforms`, `class_weights`, `build_model`.
- Produces: `train(data_dir: str, out_path: str, epochs: int = 5, batch_size: int = 32, lr: float = 1e-4, seed: int = 42, pretrained: bool = True, device: str | None = None) -> dict` (saves best checkpoint by validation loss, with test split file list stored alongside so `evaluate.py` uses the same test set; returns final metrics); CLI via `python -m brain_tumor.train --data_dir ... --out ...`.

- [ ] **Step 1: Write failing tests:** `test_train_runs_one_epoch_on_synthetic_data` (pretrained=False, epochs=1, CPU, asserts checkpoint file exists and returned dict has `val_loss`), `test_same_seed_gives_same_split`.
- [ ] **Step 2: Run** `pytest tests/test_train.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `train`** with AdamW, weighted CrossEntropyLoss, seeded torch/numpy/random; auto-select CUDA if available.
- [ ] **Step 4: Run** `pytest tests/test_train.py -v`. Expected: PASS.
- [ ] **Step 5: Commit:** `git add -A && git commit -m "add training script"`

### Task 4: Evaluation

**Files:**
- Create: `brain_tumor/evaluate.py`, `tests/test_evaluate.py`

**Interfaces:**
- Consumes: checkpoint from `train`, `MRIDataset`, `build_model`.
- Produces: `compute_metrics(y_true: list[int], y_pred: list[int]) -> dict` (keys `confusion_matrix`, `tumor_recall`, `tumor_precision`, `accuracy`); `evaluate(checkpoint_path: str, data_dir: str, device: str | None = None) -> dict` (runs on the stored test split; prints the metrics and saves a confusion matrix PNG); CLI via `python -m brain_tumor.evaluate`.

- [ ] **Step 1: Write failing tests:** `test_compute_metrics_known_values` (e.g. `y_true=[1,1,0,0]`, `y_pred=[1,0,0,0]` gives recall 0.5, precision 1.0, accuracy 0.75), `test_compute_metrics_no_predicted_tumor_does_not_divide_by_zero`.
- [ ] **Step 2: Run** `pytest tests/test_evaluate.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `compute_metrics` and `evaluate`** (sklearn metrics with `zero_division=0`).
- [ ] **Step 4: Run** `pytest tests/test_evaluate.py -v`. Expected: PASS.
- [ ] **Step 5: Commit:** `git add -A && git commit -m "add evaluation"`

### Task 5: Grad-CAM

**Files:**
- Create: `brain_tumor/gradcam.py`, `tests/test_gradcam.py`

**Interfaces:**
- Consumes: `build_model`, `MRIDataset` transforms.
- Produces: `grad_cam(model: torch.nn.Module, image: torch.Tensor, target_class: int = 1) -> numpy.ndarray` (224x224 heatmap normalized to [0, 1], hooks on `model.layer4`); `save_overlay(image_path: str, checkpoint_path: str, out_path: str) -> None`; CLI via `python -m brain_tumor.gradcam`.

- [ ] **Step 1: Write failing tests:** `test_gradcam_shape_and_range` (`pretrained=False`, random input; shape `(224, 224)`, values within [0, 1]), `test_gradcam_does_not_leave_hooks_registered`.
- [ ] **Step 2: Run** `pytest tests/test_gradcam.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `grad_cam`** with forward and backward hooks on `layer4`, ReLU of the weighted activation sum, upsample, min-max normalize; remove hooks in `finally`.
- [ ] **Step 4: Run** `pytest tests/test_gradcam.py -v`. Expected: PASS.
- [ ] **Step 5: Commit:** `git add -A && git commit -m "add grad-cam"`

### Task 6: README and end-to-end smoke test

**Files:**
- Create: `README.md`, `tests/test_smoke.py`

- [ ] **Step 1: Write failing test** `test_pipeline_end_to_end_on_synthetic_data`: synthetic dataset, `train(..., pretrained=False, epochs=1)`, `evaluate(...)`, `save_overlay(...)`; asserts the checkpoint, confusion matrix PNG and overlay PNG exist.
- [ ] **Step 2: Run** `pytest tests/test_smoke.py -v`. Expected: FAIL until all modules are wired.
- [ ] **Step 3: Write `README.md`:** the not-a-medical-device disclaimer, setup (`pip install -r requirements.txt`), expected dataset layout (`data/tumor`, `data/no_tumor`), the three CLI commands, how to read the metrics (why tumor recall matters), and the duplicate-split note.
- [ ] **Step 4: Run** `pytest -v`. Expected: all tests PASS.
- [ ] **Step 5: Commit:** `git add -A && git commit -m "add readme and smoke test"`

---

## Self-review notes

- Spec coverage: model, duplicate-aware split, class weights, metrics, Grad-CAM, README disclaimer, all in tasks 1 to 6. Multi-class, from-scratch CNN and 3D are non-goals, so no tasks.
- Types: `build_model`, `scan_dataset`, `split_dataset`, `MRIDataset`, `class_weights`, `compute_metrics`, `grad_cam` names match across tasks.
