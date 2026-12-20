"""Compare training configurations without touching the test set.

Every configuration is trained with several seeds on ONE fixed split
(`split_seed`), so differences come from the configuration and training
randomness, not from a different test set. The winner is chosen by mean
validation loss only, and recorded to summary.json before any test-set
evaluation. With --evaluate_test, the selected configuration and the
baseline are then evaluated once on the held-out test split, for reporting.
"""
import argparse
import json
import os
import statistics

from brain_tumor.evaluate import evaluate
from brain_tumor.train import train

CONFIGS = {
    # current behaviour: full fine-tuning, stretched images, current augmentation
    "baseline_full": {"strategy": "full", "resize": "stretch", "augment": "current"},
    # one change at a time against the baseline
    "staged": {"strategy": "staged", "resize": "stretch", "augment": "current"},
    "pad_resize": {"strategy": "full", "resize": "pad", "augment": "current"},
    "conservative_aug": {"strategy": "full", "resize": "stretch",
                         "augment": "conservative"},
    # all three changes together (declared before any result was seen)
    "combined": {"strategy": "staged", "resize": "pad", "augment": "conservative"},
}
VAL_KEYS = ("val_loss", "val_acc", "val_tumor_recall", "val_false_negatives")
TEST_KEYS = ("accuracy", "tumor_recall", "tumor_precision", "false_negatives",
             "false_positives")


def _mean_std(values):
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def run_experiments(data_dir, out_dir, configs=None, seeds=(0, 1, 2), split_seed=42,
                    evaluate_test=False, baseline="baseline_full", **train_kwargs):
    configs = CONFIGS if configs is None else configs
    if len(set(seeds)) != len(seeds):
        # duplicate seeds would overwrite the same checkpoint and be counted twice
        raise ValueError(f"seeds must be unique, got {list(seeds)}")
    os.makedirs(out_dir, exist_ok=True)
    results = {}
    for name, cfg in configs.items():
        runs = []
        for seed in seeds:
            ckpt = os.path.join(out_dir, name, f"seed{seed}.pt")
            print(f"=== {name} seed={seed} ===")
            res = train(data_dir, ckpt, seed=seed, split_seed=split_seed,
                        **{**train_kwargs, **cfg})
            with open(res["history_path"]) as f:
                best_row = json.load(f)[res["best_epoch"] - 1]
            runs.append({"seed": seed, "checkpoint": ckpt,
                         "best_epoch": res["best_epoch"],
                         "epochs_run": res["epochs_run"],
                         **{k: best_row[k] for k in VAL_KEYS}})
        entry = {"config": cfg, "runs": runs}
        for k in VAL_KEYS:
            entry[f"{k}_mean"], entry[f"{k}_std"] = _mean_std([r[k] for r in runs])
        results[name] = entry

    selected = min(results, key=lambda n: results[n]["val_loss_mean"])
    summary = {"split_seed": split_seed, "seeds": list(seeds),
               "selection_metric": "mean validation loss",
               "selected": selected, "selected_before_test": True,
               "configs": results}
    _write(summary, out_dir)
    _print_validation_table(summary)

    if evaluate_test:
        device = train_kwargs.get("device")
        report = {}
        for name in dict.fromkeys([selected, baseline]):
            if name not in results:
                continue
            per_run = [evaluate(r["checkpoint"], data_dir, device=device)
                       for r in results[name]["runs"]]
            rep = {"n_test": per_run[0]["n_test"],
                   "false_negatives_per_seed": [m["false_negatives"] for m in per_run]}
            for k in TEST_KEYS:
                rep[f"{k}_mean"], rep[f"{k}_std"] = _mean_std([m[k] for m in per_run])
            report[name] = rep
        summary["test_report"] = report
        _write(summary, out_dir)
        _print_test_table(summary)
    return summary


def _write(summary, out_dir):
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


def _print_validation_table(summary):
    print("\nValidation results (mean ± std over seeds; selection uses val loss only)")
    print(f"{'config':<18}{'val_loss':>16}{'val_acc':>16}{'val_recall':>16}"
          f"{'missed tumors':>16}")
    for name, c in summary["configs"].items():
        mark = "  <- selected" if name == summary["selected"] else ""
        print(f"{name:<18}"
              f"{c['val_loss_mean']:>9.3f}±{c['val_loss_std']:<6.3f}"
              f"{c['val_acc_mean']:>9.3f}±{c['val_acc_std']:<6.3f}"
              f"{c['val_tumor_recall_mean']:>9.3f}±{c['val_tumor_recall_std']:<6.3f}"
              f"{c['val_false_negatives_mean']:>9.2f}±{c['val_false_negatives_std']:<6.2f}"
              f"{mark}")


def _print_test_table(summary):
    print("\nHeld-out test (reported after selection; not used to choose)")
    for name, r in summary["test_report"].items():
        print(f"{name}: n={r['n_test']} acc={r['accuracy_mean']:.3f}±{r['accuracy_std']:.3f} "
              f"recall={r['tumor_recall_mean']:.3f}±{r['tumor_recall_std']:.3f} "
              f"precision={r['tumor_precision_mean']:.3f}±{r['tumor_precision_std']:.3f} "
              f"missed tumors per seed={r['false_negatives_per_seed']}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--evaluate_test", action="store_true",
                   help="after selection, evaluate the selected config and the "
                        "baseline on the held-out test split")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--no_pretrained", action="store_true")
    a = p.parse_args(argv)
    try:
        run_experiments(a.data_dir, a.out_dir, {n: CONFIGS[n] for n in a.configs},
                        seeds=a.seeds, split_seed=a.split_seed,
                        evaluate_test=a.evaluate_test, epochs=a.epochs,
                        batch_size=a.batch_size, pretrained=not a.no_pretrained)
    except (ValueError, FileNotFoundError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
