import math

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from brain_tumor import metrics as M


# ---- threshold metrics -------------------------------------------------------

def test_confusion_counts_known_values():
    # tn, fp, fn, tp
    assert M.confusion_counts([1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 0]) == (3, 1, 1, 2)


def test_threshold_metrics_hand_computed():
    # TP=2 FN=1 FP=1 TN=3
    m = M.threshold_metrics([1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 0])
    assert m["tumor_recall"] == pytest.approx(2 / 3)
    assert m["tumor_precision"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(3 / 4)
    assert m["npv"] == pytest.approx(3 / 4)
    assert m["f1"] == pytest.approx(2 * 2 / (2 * 2 + 1 + 1))
    assert m["accuracy"] == pytest.approx(5 / 7)


def test_threshold_metrics_undefined_are_none():
    # no tumors at all, nothing predicted as tumor
    m = M.threshold_metrics([0, 0], [0, 0])
    assert m["tumor_recall"] is None
    assert m["tumor_precision"] is None
    assert m["f1"] is None
    assert m["specificity"] == 1.0
    assert m["npv"] == 1.0
    # no negatives at all
    m = M.threshold_metrics([1, 1], [1, 0])
    assert m["specificity"] is None
    assert m["npv"] == 0.0


def test_threshold_is_inclusive():
    assert M.predict_at([0.2, 0.5, 0.7], 0.5) == [0, 1, 1]


# ---- ranking metrics ---------------------------------------------------------

def test_roc_auc_hand_computed():
    # pairs (pos, neg): (0.8,0.1)>,(0.8,0.4)>,(0.35,0.1)>,(0.35,0.4)<  -> 3/4
    assert M.roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)


def test_roc_auc_ties_count_half():
    assert M.roc_auc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)


def test_roc_auc_matches_sklearn_on_random_data():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    p = np.round(rng.random(200), 2)   # rounding forces ties
    assert M.roc_auc(y, p) == pytest.approx(roc_auc_score(y, p))


def test_average_precision_matches_sklearn():
    y = [0, 0, 1, 1]
    p = [0.1, 0.4, 0.35, 0.8]
    # ranked: 0.8(+) P=1 R=.5, 0.4(-), 0.35(+) P=2/3 R=1 -> AP = .5*1 + .5*2/3
    assert M.average_precision(y, p) == pytest.approx(0.5 + 1 / 3)
    assert M.average_precision(y, p) == pytest.approx(average_precision_score(y, p))


@pytest.mark.parametrize("y", [[0, 0, 0], [1, 1, 1]])
def test_ranking_metrics_single_class_return_none(y):
    p = [0.2, 0.5, 0.9]
    assert M.roc_auc(y, p) is None
    assert M.average_precision(y, p) is None
    assert M.roc_curve_points(y, p) is None
    assert M.pr_curve_points(y, p) is None


def test_roc_curve_points_are_plain_lists_from_origin_to_corner():
    pts = M.roc_curve_points([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    assert pts["fpr"][0] == 0.0 and pts["tpr"][0] == 0.0
    assert pts["fpr"][-1] == 1.0 and pts["tpr"][-1] == 1.0
    assert len(pts["fpr"]) == len(pts["tpr"]) == len(pts["thresholds"])
    assert all(isinstance(v, float) for v in pts["fpr"] + pts["tpr"] + pts["thresholds"])
    assert all(math.isfinite(v) for v in pts["thresholds"])


def test_pr_curve_points():
    pts = M.pr_curve_points([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    assert len(pts["precision"]) == len(pts["recall"])
    assert pts["recall"][0] == 1.0 and pts["recall"][-1] == 0.0
    assert pts["prevalence"] == 0.5


# ---- calibration -------------------------------------------------------------

def test_brier_hand_computed():
    assert M.brier_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(0.025)


def test_ece_hand_computed_one_per_bin():
    # bins 1,2,8,9 each hold one case: gaps .1 .2 .2 .1, equal weights -> .15
    assert M.expected_calibration_error(
        [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(0.15)


def test_ece_weights_bins_by_count():
    # bin 0 (3 cases): mean p .05, frac pos 0 -> gap .05
    # bin 9 (1 case):  mean p .95, frac pos 0 -> gap .95
    y = [0, 0, 0, 0]
    p = [0.05, 0.05, 0.05, 0.95]
    assert M.expected_calibration_error(y, p) == pytest.approx(0.75 * 0.05 + 0.25 * 0.95)


def test_ece_perfectly_calibrated_is_zero():
    y = [1, 0, 1, 0]
    p = [0.5, 0.5, 0.5, 0.5]
    assert M.expected_calibration_error(y, p) == pytest.approx(0.0)


def test_reliability_bins_edges_and_empty_bins():
    bins = M.reliability_bins([0, 1, 1], [0.0, 1.0, 0.95], n_bins=10)
    assert len(bins) == 10
    assert bins[0]["lower"] == 0.0 and bins[-1]["upper"] == 1.0
    assert bins[0]["count"] == 1 and bins[0]["frac_pos"] == 0.0
    # 1.0 falls into the last bin, together with 0.95
    assert bins[9]["count"] == 2
    assert bins[9]["mean_prob"] == pytest.approx(0.975)
    assert bins[9]["frac_pos"] == 1.0
    assert bins[5]["count"] == 0 and bins[5]["mean_prob"] is None
    assert sum(b["count"] for b in bins) == 3


def test_reliability_bins_rejects_bad_probs():
    with pytest.raises(ValueError):
        M.reliability_bins([0], [1.5])


# ---- Wilson ------------------------------------------------------------------

def test_wilson_known_values():
    lo, hi = M.wilson_interval(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4)
    assert hi == pytest.approx(0.7634, abs=1e-4)
    lo, hi = M.wilson_interval(0, 10)
    assert lo == 0.0
    assert hi == pytest.approx(0.2775, abs=1e-4)
    lo, hi = M.wilson_interval(10, 10)
    assert hi == 1.0
    assert lo == pytest.approx(1 - 0.2775, abs=1e-4)


def test_wilson_empty_is_none():
    assert M.wilson_interval(0, 0) == (None, None)


def test_wilson_alpha_widens_interval():
    lo95, hi95 = M.wilson_interval(7, 20, alpha=0.05)
    lo99, hi99 = M.wilson_interval(7, 20, alpha=0.01)
    assert lo99 < lo95 < 7 / 20 < hi95 < hi99


def test_proportion_cis_uses_the_right_denominators():
    y_true = [1, 1, 1, 0, 0, 0, 0]
    y_pred = [1, 1, 0, 1, 0, 0, 0]
    cis = M.proportion_cis(y_true, y_pred)
    assert (cis["tumor_recall"]["successes"], cis["tumor_recall"]["n"]) == (2, 3)
    assert (cis["specificity"]["successes"], cis["specificity"]["n"]) == (3, 4)
    assert (cis["accuracy"]["successes"], cis["accuracy"]["n"]) == (5, 7)
    assert (cis["tumor_precision"]["successes"], cis["tumor_precision"]["n"]) == (2, 3)
    assert (cis["npv"]["successes"], cis["npv"]["n"]) == (3, 4)
    assert cis["tumor_recall"]["low"] == pytest.approx(M.wilson_interval(2, 3)[0])


# ---- bootstrap ---------------------------------------------------------------

Y = [1, 1, 1, 1, 0, 0, 0, 0, 1, 0]
P = [0.9, 0.8, 0.3, 0.7, 0.2, 0.6, 0.1, 0.4, 0.55, 0.05]


def test_bootstrap_is_deterministic_with_seed():
    a = M.bootstrap_ci(Y, P, 0.5, "accuracy", n_boot=300, seed=3)
    b = M.bootstrap_ci(Y, P, 0.5, "accuracy", n_boot=300, seed=3)
    c = M.bootstrap_ci(Y, P, 0.5, "accuracy", n_boot=300, seed=4)
    assert a == b
    assert a != c


def test_bootstrap_ci_brackets_point_estimate():
    for name in M.DEFAULT_BOOTSTRAP_METRICS:
        r = M.bootstrap_ci(Y, P, 0.5, name, n_boot=500)
        assert r["low"] <= r["point"] <= r["high"], name
        assert 0 < r["n_used"] <= 500
        assert r["n_boot"] == 500


def test_bootstrap_skips_undefined_resamples():
    # 1 tumor in 10: many resamples hold no tumor -> recall / AUC undefined
    y = [1] + [0] * 9
    p = [0.9] + [0.1] * 9
    r = M.bootstrap_ci(y, p, 0.5, "tumor_recall", n_boot=400, seed=0)
    # P(resample has no tumor) = 0.9**10 ~ 0.35
    assert 200 < r["n_used"] < 330
    assert r["low"] == r["high"] == 1.0
    # accuracy is always defined
    assert M.bootstrap_ci(y, p, 0.5, "accuracy", n_boot=400)["n_used"] == 400


def test_bootstrap_never_defined_gives_none():
    r = M.bootstrap_ci([0, 0, 0], [0.1, 0.2, 0.3], 0.5, "roc_auc", n_boot=50)
    assert r["point"] is None
    assert r["n_used"] == 0
    assert r["low"] is None and r["high"] is None


def test_bootstrap_accepts_callable():
    def mean_prob(y_true, y_prob, threshold):
        return float(np.mean(y_prob))
    r = M.bootstrap_ci(Y, P, 0.5, mean_prob, n_boot=200)
    assert r["metric"] == "mean_prob"
    assert r["point"] == pytest.approx(np.mean(P))


def test_bootstrap_unknown_metric_raises():
    with pytest.raises(ValueError, match="unknown metric"):
        M.bootstrap_ci(Y, P, 0.5, "nope", n_boot=10)


def test_bootstrap_cis_shares_resamples_with_single_metric_version():
    many = M.bootstrap_cis(Y, P, 0.5, n_boot=200, seed=7)
    assert set(many) == set(M.DEFAULT_BOOTSTRAP_METRICS)
    one = M.bootstrap_ci(Y, P, 0.5, "specificity", n_boot=200, seed=7)
    assert many["specificity"] == one


def test_bootstrap_ci_width_shrinks_with_more_data():
    rng = np.random.default_rng(0)
    y_big = rng.integers(0, 2, 400)
    p_big = y_big * 0.3 + rng.random(400) * 0.7   # overlapping classes
    small = M.bootstrap_ci(y_big[:20], p_big[:20], 0.5, "accuracy", n_boot=500)
    big = M.bootstrap_ci(y_big, p_big, 0.5, "accuracy", n_boot=500)
    assert (big["high"] - big["low"]) < (small["high"] - small["low"])


def test_bootstrap_validates_inputs():
    with pytest.raises(ValueError):
        M.bootstrap_ci([], [], 0.5, "accuracy")
    with pytest.raises(ValueError):
        M.bootstrap_ci([1, 0], [0.5], 0.5, "accuracy")
    with pytest.raises(ValueError):
        M.bootstrap_ci([1, 0], [0.5, 0.5], 0.5, "accuracy", n_boot=0)
    with pytest.raises(ValueError):
        M.bootstrap_ci([1, 0], [0.5, 0.5], 0.5, "accuracy", alpha=1.5)


def test_results_are_plain_python_types():
    import json
    out = {
        "boot": M.bootstrap_cis(Y, P, 0.5, n_boot=50),
        "wilson": M.proportion_cis(Y, M.predict_at(P, 0.5)),
        "bins": M.reliability_bins(Y, P),
        "thr": M.threshold_metrics(Y, M.predict_at(P, 0.5)),
        "auc": M.roc_auc(np.array(Y), np.array(P)),
        "ap": M.average_precision(Y, P),
        "brier": M.brier_score(Y, P),
        "ece": M.expected_calibration_error(Y, P),
    }
    json.dumps(out, allow_nan=False)
    assert type(out["auc"]) is float and type(out["ece"]) is float
