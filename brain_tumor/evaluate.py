"""Evaluate a trained checkpoint on its stored held-out test split."""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader  # noqa: E402

from brain_tumor.data import MRIDataset, build_transforms  # noqa: E402
from brain_tumor.model import build_model, load_checkpoint  # noqa: E402


def compute_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "confusion_matrix": cm.tolist(),
        "false_negatives": int(cm[1][0]),   # tumors predicted as no_tumor
        "false_positives": int(cm[0][1]),   # healthy scans flagged as tumor
        "tumor_recall": float(recall_score(
            y_true, y_pred, pos_label=1, zero_division=0)),
        "tumor_precision": float(precision_score(
            y_true, y_pred, pos_label=1, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def _save_confusion_matrix(cm, class_names, path):
    fig, ax = plt.subplots(figsize=(4, 4))
    try:
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(class_names)), labels=class_names)
        ax.set_yticks(range(len(class_names)), labels=class_names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        top = max(max(r) for r in cm) or 1
        for i, row in enumerate(cm):
            for j, v in enumerate(row):
                ax.text(j, i, str(v), ha="center", va="center",
                        color="white" if v > top / 2 else "black")
        fig.tight_layout()
        fig.savefig(path)
    finally:
        plt.close(fig)


def evaluate(checkpoint_path, data_dir, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = load_checkpoint(checkpoint_path, device)
    class_names = ckpt.get("class_names", ["no_tumor", "tumor"])
    # checkpoints written before the resize option existed used "stretch"
    resize = ckpt.get("config", {}).get("resize", "stretch")

    items = [(os.path.join(data_dir, rel), int(label))
             for rel, label in ckpt["test_items"]]
    missing = [p for p, _ in items if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(items)} test images missing under "
            f"'{data_dir}'; first missing: {missing[0]}")

    model = build_model(pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    loader = DataLoader(MRIDataset(items, build_transforms(False, resize=resize)),
                        batch_size=32, shuffle=False, num_workers=0)
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            y_pred.extend(model(x.to(device)).argmax(1).cpu().tolist())
            y_true.extend(y.tolist())

    metrics = compute_metrics(y_true, y_pred)
    png = os.path.splitext(checkpoint_path)[0] + "_confusion_matrix.png"
    _save_confusion_matrix(metrics["confusion_matrix"], class_names, png)

    cm = metrics["confusion_matrix"]
    w = max(len(n) for n in class_names) + 2
    print(f"Test images: {len(items)}")
    print("Confusion matrix (rows = true, cols = predicted):")
    print(" " * w + "".join(f"{n:>{w}}" for n in class_names))
    for name, row in zip(class_names, cm):
        print(f"{name:<{w}}" + "".join(f"{v:>{w}}" for v in row))
    n_tumor = sum(cm[1])
    print(f"False negatives (missed tumors): {metrics['false_negatives']} of {n_tumor}")
    print(f"False positives (false alarms):  {metrics['false_positives']} of {sum(cm[0])}")
    print(f"Tumor recall:    {metrics['tumor_recall']:.3f}")
    print(f"Tumor precision: {metrics['tumor_precision']:.3f}")
    print(f"Accuracy:        {metrics['accuracy']:.3f}")
    print(f"Confusion matrix saved to {png}")

    return {**metrics, "n_test": len(items), "confusion_matrix_path": png}


def main(argv=None):
    p = argparse.ArgumentParser(description="Evaluate on the checkpoint's test split.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_dir", required=True)
    a = p.parse_args(argv)
    try:
        evaluate(a.checkpoint, a.data_dir)
    except (ValueError, FileNotFoundError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
