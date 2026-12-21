---
title: OpenBrain MRI Tumor Research Demo
emoji: 🧠
colorFrom: gray
colorTo: red
sdk: static
app_file: index.html
pinned: false
---

# OpenBrain: brain MRI tumor research demo

> **Research and education only. Not a medical device. It must not be used to diagnose, treat or rule out any condition.** A wrong answer is likely on images unlike its training data. Anyone with a health concern should see a doctor.

Open one 2-D brain MRI slice: a DICOM file (.dcm) from the scanner, or a PNG or JPG. DICOM results have not been validated: the models were trained on PNG and JPG exports. **Everything runs in your browser** (ONNX Runtime Web): the image is never uploaded. The models (about 150 MB) download once and stay in the browser's cache. The demo shows:

- a verdict: **TUMOR**, **NO TUMOR**, **UNSURE** (calibrated P(tumor) between 0.2 and 0.8) or **NOT A BRAIN MRI?** (the image is colourful, or unlike the training images to the model)
- the most likely tumor type (glioma, meningioma or pituitary) for a TUMOR verdict
- a Grad-CAM heatmap of where the classifier looked (not proof that it looked at the right thing)
- an outline of the tumor for a TUMOR verdict, with its area as a share of the image (not a measurement)

The browser version reproduces the Python app: on 300 test images (MRIs from several sources, X-rays, charts, photos, noise) it gave identical verdicts and tumor types, pixel-identical brain crops, probabilities within 0.00001 and outlines overlapping the Python ones by at least 0.9999 (`web/test/parity.test.mjs` in the repository).

## How well it works

Source code, full results and every caveat: the project's GitHub repository (README).

- **Tumor / no tumor** (ResNet-18 on brain-cropped slices): 98.8% accuracy on a held-out split of public Kaggle data. On 627 images from PMRAM, an external dataset from Bangladesh, after removing near-copies of training images: 98.7% accuracy (8 of 518 tumors missed, 0 of 109 no-tumor images wrong). PMRAM turned out to be partly repackaged public data, so this is a weak external test.
- **Tumor type:** 98.3% on its held-out split, 97.1% on PMRAM tumors.
- **Tumor outline** (U-Net): average overlap with the hand-drawn masks (Dice) 0.80 on 45 held-out patients. Glioma is weakest (0.69).

Known limits:
- **Source confound in the training data.** Almost all no-tumor training images come from a single source (Br35H). Part of what the model learned may be that source rather than anatomy.
- **Unmeasured beyond public data.** Accuracy on scans from other hospitals, scanners or MRI sequences is unknown.
- **The MRI check is a filter, not a guarantee.** 9 of 300 test photos still passed it.

## Data

Trained only on public datasets:
- Figshare brain tumor dataset, Cheng et al. 2015 ([figshare 1512427](https://doi.org/10.6084/m9.figshare.1512427.v5), CC BY 4.0). Used for the tumor images and the outline masks. J. Cheng et al., "Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation and Partition", PLoS ONE 10(10), 2015.
- Kaggle "Brain Tumor MRI Dataset" (M. Nickparvar), which combines figshare, SARTAJ and Br35H.
- Br35H (Hamada, 2020).
- Kaggle "Brain MRI Images for Brain Tumor Detection" (N. Chakrabarty).
