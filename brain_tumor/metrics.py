"""Binary-classification metrics for tumor (1) vs no_tumor (0).

Pure numpy / sklearn, no torch. Every function takes plain sequences or
arrays and returns plain Python floats / ints / lists, so results can go
straight into JSON. A metric whose denominator is empty on the given data
(e.g. recall with no tumors, ROC AUC with one class) returns None instead of
crashing or inventing a value.

Uncertainty comes in two flavours, reported side by side:
- Wilson score intervals for proportions (recall, specificity, precision,
  NPV, accuracy). Closed-form, well behaved for small n and for 0% / 100%
  (where the plain normal interval collapses to zero width).
- Percentile bootstrap intervals: resample test cases with replacement and
  recompute the metric. Works for any metric, including ROC AUC, but with
  tiny n it is too narrow, and at 100% recall every resample gives 100%,
  so the interval is [1, 1]. Prefer Wilson for proportions on small test sets.
"""
from statistics import NormalDist

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve


def _arrays(y_true, y_prob=None):
    y = np.asarray(y_true, dtype=int).ravel()
    if y_prob is None:
        return y
    p = np.asarray(y_prob, dtype=float).ravel()
    if len(y) != len(p):
        raise ValueError(f"y_true has {len(y)} entries but y_prob has {len(p)}")
    return y, p


def _div(num, den):
    return float(num / den) if den else None


def _both_classes(y):
    return bool(np.any(y == 1) and np.any(y == 0))


# ---- threshold metrics -------------------------------------------------------

def predict_at(y_prob, threshold):
    """Class 1 (tumor) when P(tumor) >= threshold, else 0."""
    return (np.asarray(y_prob, dtype=float).ravel() >= threshold).astype(int).tolist()


def confusion_counts(y_true, y_pred):
    """(tn, fp, fn, tp) as ints."""
    y, yp = _arrays(y_true), _arrays(y_pred)
    if len(y) != len(yp):
        raise ValueError(f"y_true has {len(y)} entries but y_pred has {len(yp)}")
    tp = int(np.sum((y == 1) & (yp == 1)))
    tn = int(np.sum((y == 0) & (yp == 0)))
    fp = int(np.sum((y == 0) & (yp == 1)))
    fn = int(np.sum((y == 1) & (yp == 0)))
    return tn, fp, fn, tp


def threshold_metrics(y_true, y_pred):
    """Metrics of hard predictions; None where the denominator is 0."""
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)
    return {
        "accuracy": _div(tp + tn, tn + fp + fn + tp),
        "tumor_recall": _div(tp, tp + fn),        # sensitivity
        "tumor_precision": _div(tp, tp + fp),     # PPV
        "specificity": _div(tn, tn + fp),
        "npv": _div(tn, tn + fn),
        "f1": _div(2 * tp, 2 * tp + fp + fn),
    }


# ---- ranking metrics (threshold-free) ---------------------------------------

def roc_auc(y_true, y_prob):
    """Area under the ROC curve: the probability that a random tumor scores
    higher than a random non-tumor (ties count half). None with one class."""
    y, p = _arrays(y_true, y_prob)
    if not _both_classes(y):
        return None
    ranks = rankdata(p)  # average ranks, so ties count half
    n_pos = int(np.sum(y == 1))
    n_neg = len(y) - n_pos
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y_true, y_prob):
    """PR AUC as average precision (sklearn's step-wise definition, no
    interpolation). None unless both classes are present."""
    y, p = _arrays(y_true, y_prob)
    if not _both_classes(y):
        return None
    return float(average_precision_score(y, p))


def roc_curve_points(y_true, y_prob):
    """{"fpr", "tpr", "thresholds"} lists for plotting, or None with one class.
    sklearn's leading +inf threshold (nothing flagged) is reported as 1.0."""
    y, p = _arrays(y_true, y_prob)
    if not _both_classes(y):
        return None
    fpr, tpr, thr = roc_curve(y, p, drop_intermediate=False)
    thr = np.where(np.isfinite(thr), thr, 1.0)
    return {"fpr": [float(v) for v in fpr], "tpr": [float(v) for v in tpr],
            "thresholds": [float(v) for v in thr]}


def pr_curve_points(y_true, y_prob):
    """{"precision", "recall", "thresholds", "prevalence"} for plotting, or
    None with one class. Recall runs from 1 down to 0, as in sklearn."""
    y, p = _arrays(y_true, y_prob)
    if not _both_classes(y):
        return None
    prec, rec, thr = precision_recall_curve(y, p)
    return {"precision": [float(v) for v in prec], "recall": [float(v) for v in rec],
            "thresholds": [float(v) for v in thr],
            "prevalence": float(np.mean(y))}


# ---- calibration -------------------------------------------------------------

def brier_score(y_true, y_prob):
    """Mean squared error between P(tumor) and the 0/1 label (lower is better)."""
    y, p = _arrays(y_true, y_prob)
    if len(y) == 0:
        return None
    return float(np.mean((p - y) ** 2))


def reliability_bins(y_true, y_prob, n_bins=10):
    """Equal-width bins over [0, 1]: bin i holds probs in [i/n, (i+1)/n),
    the last bin also holds 1.0. Each bin: lower, upper, count, mean_prob
    (mean P(tumor)) and frac_pos (observed tumor rate); means are None for
    empty bins."""
    y, p = _arrays(y_true, y_prob)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    if np.any((p < 0) | (p > 1)) or np.any(~np.isfinite(p)):
        raise ValueError("probabilities must lie in [0, 1]")
    idx = np.clip(np.floor(p * n_bins).astype(int), 0, n_bins - 1)
    bins = []
    for i in range(n_bins):
        m = idx == i
        c = int(m.sum())
        bins.append({
            "lower": i / n_bins, "upper": (i + 1) / n_bins, "count": c,
            "mean_prob": float(p[m].mean()) if c else None,
            "frac_pos": float(y[m].mean()) if c else None,
        })
    return bins


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Sum over bins of (bin count / N) * |observed tumor rate - mean P(tumor)|."""
    bins = reliability_bins(y_true, y_prob, n_bins)
    n = sum(b["count"] for b in bins)
    if n == 0:
        return None
    return float(sum(b["count"] / n * abs(b["frac_pos"] - b["mean_prob"])
                     for b in bins if b["count"]))


# ---- Wilson score interval ---------------------------------------------------

def wilson_interval(successes, n, alpha=0.05):
    """Wilson score interval for a binomial proportion; (None, None) if n == 0."""
    if n == 0:
        return None, None
    if not 0 <= successes <= n:
        raise ValueError(f"successes={successes} must lie in [0, n={n}]")
    z = NormalDist().inv_cdf(1 - alpha / 2)
    phat = successes / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    # float noise would leave 0/n a hair above 0 and n/n a hair below 1
    lo = 0.0 if successes == 0 else float(max(0.0, center - half))
    hi = 1.0 if successes == n else float(min(1.0, center + half))
    return lo, hi


def proportion_cis(y_true, y_pred, alpha=0.05):
    """Wilson intervals for each proportion-type metric of hard predictions."""
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)
    parts = {
        "accuracy": (tp + tn, tn + fp + fn + tp),
        "tumor_recall": (tp, tp + fn),
        "tumor_precision": (tp, tp + fp),
        "specificity": (tn, tn + fp),
        "npv": (tn, tn + fn),
    }
    out = {}
    for name, (k, n) in parts.items():
        lo, hi = wilson_interval(k, n, alpha)
        out[name] = {"low": lo, "high": hi, "successes": k, "n": n}
    return out


# ---- bootstrap ---------------------------------------------------------------

def _thr_metric(key):
    def fn(y_true, y_prob, threshold):
        return threshold_metrics(y_true, predict_at(y_prob, threshold))[key]
    fn.__name__ = key
    return fn


METRICS = {
    **{k: _thr_metric(k) for k in ("accuracy", "tumor_recall", "tumor_precision",
                                   "specificity", "npv", "f1")},
    "roc_auc": lambda y, p, t: roc_auc(y, p),
    "pr_auc": lambda y, p, t: average_precision(y, p),
    "brier": lambda y, p, t: brier_score(y, p),
}
DEFAULT_BOOTSTRAP_METRICS = ("accuracy", "tumor_recall", "tumor_precision",
                             "specificity", "roc_auc")


def _resolve(metric):
    if callable(metric):
        return getattr(metric, "__name__", "metric"), metric
    if metric not in METRICS:
        raise ValueError(f"unknown metric '{metric}'; choose from {sorted(METRICS)} "
                         "or pass a callable(y_true, y_prob, threshold)")
    return metric, METRICS[metric]


def bootstrap_cis(y_true, y_prob, threshold=0.5, metrics=DEFAULT_BOOTSTRAP_METRICS,
                  n_boot=2000, alpha=0.05, seed=0):
    """Percentile bootstrap CIs for several metrics on the same resamples.

    Each of `n_boot` resamples draws len(y) cases with replacement; a metric
    that is undefined on a resample (returns None, e.g. recall with no tumor
    drawn) skips that resample, and "n_used" says how many were used. The
    interval is the [alpha/2, 1 - alpha/2] percentiles of the used values;
    low/high are None when no resample was usable. Deterministic for a seed.
    `metrics` holds names from METRICS or callables(y_true, y_prob, threshold).
    """
    y, p = _arrays(y_true, y_prob)
    if len(y) == 0:
        raise ValueError("need at least one case to bootstrap")
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    resolved = [_resolve(m) for m in metrics]
    values = {name: [] for name, _ in resolved}
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yb, pb = y[idx], p[idx]
        for name, fn in resolved:
            v = fn(yb, pb, threshold)
            if v is not None:
                values[name].append(v)
    out = {}
    for name, fn in resolved:
        vals = values[name]
        point = fn(y, p, threshold)
        lo = hi = None
        if vals:
            lo, hi = (float(v) for v in np.percentile(vals, [100 * alpha / 2,
                                                             100 * (1 - alpha / 2)]))
        out[name] = {"metric": name, "point": None if point is None else float(point),
                     "low": lo, "high": hi, "n_used": len(vals), "n_boot": int(n_boot),
                     "alpha": float(alpha), "seed": seed}
    return out


def bootstrap_ci(y_true, y_prob, threshold=0.5, metric="accuracy", n_boot=2000,
                 alpha=0.05, seed=0):
    """Percentile bootstrap CI for one metric (name or callable); see bootstrap_cis."""
    name, fn = _resolve(metric)
    return bootstrap_cis(y_true, y_prob, threshold, [fn if callable(metric) else name],
                         n_boot, alpha, seed)[name]
