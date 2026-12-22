"""The statistics must agree with standard libraries and stay honest when nothing is there."""

import numpy as np
import pytest
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score

from src.stats_utils import (
    auc,
    auc_with_ci,
    best_layer_test,
    bootstrap_ci,
    first_lasting,
    macro_f1,
    sign_flip_test,
    slope_test,
)


def test_auc_and_f1_agree_with_scikit_learn():
    rng = np.random.default_rng(0)
    scores, labels = rng.normal(size=(200, 5)).round(1), rng.integers(0, 2, 200)  # rounding makes ties
    expected = [roc_auc_score(labels, scores[:, j]) for j in range(5)]
    np.testing.assert_allclose(auc(scores, labels), expected)
    guesses = rng.integers(0, 2, 200)
    assert np.isclose(macro_f1(labels, guesses), f1_score(labels, guesses, average="macro"))


def test_auc_ignores_a_shift_shared_by_all_puzzles():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, 100)
    scores = rng.normal(size=100) + labels
    assert np.isclose(auc(scores, labels), auc(scores + 10, labels))


def test_auc_with_one_kind_of_label_is_undefined():
    assert np.isnan(auc(np.arange(3.0), np.ones(3)))


def test_intervals_contain_the_estimate():
    rng = np.random.default_rng(2)
    table = auc_with_ci(rng.normal(size=(80, 3)), rng.integers(0, 2, 80), n_boot=200)
    assert ((table["low"] <= table["auc"]) & (table["auc"] <= table["high"])).all()
    mean, low, high = bootstrap_ci([0, 1, 1, 1])
    assert low <= mean == 0.75 <= high


def test_sign_flip_t_values_agree_with_scipy():
    effects = np.random.default_rng(3).normal(0.2, 1, size=(40, 6))
    result = sign_flip_test(effects, n_perm=100)
    np.testing.assert_allclose(result.t, stats.ttest_1samp(effects, 0).statistic)


def test_false_alarms_stay_near_five_percent():
    rng = np.random.default_rng(4)
    alarms_flip, alarms_layer = 0, 0
    for seed in range(200):
        shared = rng.normal(size=(40, 1))
        noise = shared + 0.5 * rng.normal(size=(40, 20))  # neighbouring layers look alike
        alarms_flip += (sign_flip_test(noise, n_perm=200, seed=seed).p < 0.05).any()
        alarms_layer += (
            best_layer_test(noise, rng.integers(0, 2, 40), n_perm=100, seed=seed)["p_value"] < 0.05
        )
    assert alarms_flip / 200 < 0.11
    assert alarms_layer / 200 < 0.11


def test_planted_effects_are_found_where_they_are():
    rng = np.random.default_rng(5)
    effects = rng.normal(size=(100, 32))
    effects[:, 20:] += 0.8
    result = sign_flip_test(effects)
    assert first_lasting(result.positive) == 20
    assert not result.negative.any()

    labels = rng.integers(0, 2, 200)
    scores = rng.normal(size=(200, 10))
    scores[:, 7] += labels
    best = best_layer_test(scores, labels, n_perm=200)
    assert best["best_column"] == 7 and best["p_value"] < 0.05


def test_constant_columns_are_never_significant():
    assert (sign_flip_test(np.zeros((10, 3)), n_perm=50).p == 1).all()


def test_slope_test_agrees_with_scipy_and_corrects_for_many_tests():
    rng = np.random.default_rng(0)
    x = rng.normal(size=40)
    effect = 0.4 * x + rng.normal(size=40)
    ours, reference = slope_test(x, effect[:, None], n_perm=20000), stats.linregress(x, effect)
    assert ours.slope[0] == pytest.approx(reference.slope)
    assert ours.p[0] == pytest.approx(reference.pvalue, abs=0.01)

    # With 30 tests at once and nothing to find, at most about 5% of the experiments may raise an alarm.
    alarms = [
        slope_test(x, rng.normal(size=(40, 6, 5)), n_perm=200, seed=i).p.min() < 0.05 for i in range(200)
    ]
    assert np.mean(alarms) < 0.1
    # A constant x carries no information.
    assert (slope_test(np.ones(40), rng.normal(size=(40, 3))).p == 1).all()


def test_first_lasting():
    assert first_lasting([1, 0, 1, 1, 1, 0]) == 2
    assert first_lasting([0, 1, 1, 0]) is None
    assert first_lasting([0, 0, 1, 1]) == 2  # lasts until the end
    assert first_lasting([]) is None
