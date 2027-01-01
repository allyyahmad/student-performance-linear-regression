"""Correctness tests for linreg_numpy: cost, gradients, gradient descent vs closed form, metrics, encoding."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from linreg_numpy import (BINARY_MAPS, ORDINAL_MAPS, compute_cost, compute_gradients,  # noqa: E402
                          encode_features, fit_standardizer, gradient_descent, normal_equation,
                          predict, regression_metrics, standardize)


def make_data(m=200, n=5, noise=0.1, seed=0):
    """Random linear data y = X @ w_true + b_true + noise, with standardised features."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(m, n))
    X = standardize(X, *fit_standardizer(X))
    w_true = rng.normal(size=n) * 3
    b_true = 10.0
    y = X @ w_true + b_true + noise * rng.normal(size=m)
    return X, y, w_true, b_true


def numerical_gradients(X, y, w, b, eps=1e-6):
    dw = np.zeros_like(w)
    for j in range(len(w)):
        step = np.zeros_like(w)
        step[j] = eps
        dw[j] = (compute_cost(X, y, w + step, b) - compute_cost(X, y, w - step, b)) / (2 * eps)
    db = (compute_cost(X, y, w, b + eps) - compute_cost(X, y, w, b - eps)) / (2 * eps)
    return dw, db


# ---------- model and cost ----------

def test_predict_is_affine():
    X = np.array([[1.0, 2.0], [3.0, -1.0]])
    np.testing.assert_allclose(predict(X, np.array([2.0, 0.5]), 1.0), [4.0, 6.5])


def test_cost_known_value():
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([1.0, 2.0, 3.0])
    assert compute_cost(X, y, np.array([1.0]), 0.0) == 0.0
    # residuals 1, 1, 1  ->  3 / (2 * 3)
    assert compute_cost(X, y, np.array([1.0]), 1.0) == pytest.approx(0.5)


# ---------- gradients ----------

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gradients_match_numerical(seed):
    X, y, _, _ = make_data(m=50, n=4, seed=seed)
    rng = np.random.default_rng(seed + 100)
    w, b = rng.normal(size=4), float(rng.normal())
    dw, db = compute_gradients(X, y, w, b)
    dw_num, db_num = numerical_gradients(X, y, w, b)
    np.testing.assert_allclose(dw, dw_num, rtol=1e-6, atol=1e-8)
    assert db == pytest.approx(db_num, rel=1e-6, abs=1e-8)


def test_gradient_is_zero_at_least_squares_solution():
    X, y, _, _ = make_data()
    w, b = normal_equation(X, y)
    dw, db = compute_gradients(X, y, w, b)
    np.testing.assert_allclose(dw, 0, atol=1e-10)
    assert db == pytest.approx(0, abs=1e-10)


# ---------- gradient descent ----------

def test_gradient_descent_matches_normal_equation():
    X, y, _, _ = make_data()
    w_gd, b_gd, _ = gradient_descent(X, y, alpha=0.1, tol=1e-14, verbose_every=0)
    w_ne, b_ne = normal_equation(X, y)
    np.testing.assert_allclose(w_gd, w_ne, atol=1e-5)
    assert b_gd == pytest.approx(b_ne, abs=1e-5)


def test_normal_equation_matches_numpy_lstsq():
    X, y, _, _ = make_data(n=7, seed=3)
    w, b = normal_equation(X, y)
    theta, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), y, rcond=None)
    np.testing.assert_allclose(np.r_[b, w], theta, atol=1e-10)


def test_recovers_noiseless_parameters():
    X, y, w_true, b_true = make_data(noise=0.0, seed=4)
    w, b, _ = gradient_descent(X, y, alpha=0.3, tol=1e-16, verbose_every=0)
    np.testing.assert_allclose(w, w_true, atol=1e-6)
    assert b == pytest.approx(b_true, abs=1e-6)


def test_cost_decreases_monotonically_for_stable_learning_rate():
    X, y, _, _ = make_data()
    _, _, history = gradient_descent(X, y, alpha=0.1, max_iters=300, tol=0, verbose_every=0)
    assert np.all(np.diff(history) <= 1e-12)
    assert history[-1] < history[0]


def test_too_large_learning_rate_diverges():
    X, y, _, _ = make_data()
    _, _, history = gradient_descent(X, y, alpha=2.5, max_iters=50, tol=0, verbose_every=0)
    assert history[-1] > history[0]


def test_tol_zero_runs_all_iterations_and_history_length():
    X, y, _, _ = make_data()
    _, _, history = gradient_descent(X, y, max_iters=37, tol=0, verbose_every=0)
    assert len(history) == 38  # initial cost + one per iteration


def test_verbosity(capsys):
    X, y, _, _ = make_data()
    gradient_descent(X, y, verbose_every=0)
    assert capsys.readouterr().out == ""
    gradient_descent(X, y, verbose_every=10)
    out = capsys.readouterr().out
    assert "Iteration    10" in out and "Converged after" in out


def test_gradient_descent_is_deterministic():
    X, y, _, _ = make_data()
    w1, b1, h1 = gradient_descent(X, y, verbose_every=0)
    w2, b2, h2 = gradient_descent(X, y, verbose_every=0)
    np.testing.assert_array_equal(w1, w2)
    assert b1 == b2 and h1 == h2


# ---------- preprocessing ----------

def test_standardizer_uses_training_statistics_only():
    rng = np.random.default_rng(5)
    X_train = rng.normal(5, 2, size=(500, 3))
    X_test = rng.normal(8, 2, size=(100, 3))
    mu, sigma = fit_standardizer(X_train)
    Z_train, Z_test = standardize(X_train, mu, sigma), standardize(X_test, mu, sigma)
    np.testing.assert_allclose(Z_train.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(Z_train.std(axis=0), 1, atol=1e-12)
    assert np.all(Z_test.mean(axis=0) > 1)  # shifted test data stays shifted


def test_encode_features():
    df = pd.DataFrame({
        "Parental_Involvement": ["Low", "High", None],
        "Peer_Influence": ["Negative", "Neutral", "Positive"],
        "Gender": ["Male", "Female", "Unknown"],
        "Hours_Studied": [10, 20, 30],
    })
    out = encode_features(df)
    assert out["Parental_Involvement"].tolist()[:2] == [1, 3]
    assert np.isnan(out["Parental_Involvement"].iloc[2])  # missing stays missing
    assert out["Peer_Influence"].tolist() == [-1, 0, 1]
    assert out["Gender"].iloc[:2].tolist() == [1, 0]
    assert np.isnan(out["Gender"].iloc[2])  # unknown category -> NaN
    assert out["Hours_Studied"].tolist() == [10, 20, 30]  # numeric columns untouched
    assert df["Gender"].iloc[0] == "Male"  # input not modified


def test_encoding_maps_are_ordered_and_binary():
    for mapping in ORDINAL_MAPS.values():
        assert len(mapping) == 3 and sorted(mapping.values()) == list(mapping.values())
    for mapping in BINARY_MAPS.values():
        assert sorted(mapping.values()) == [0, 1]


# ---------- metrics ----------

def test_metrics_perfect_and_mean_predictions():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    perfect = regression_metrics(y, y)
    assert perfect["RMSE"] == 0 and perfect["MAE"] == 0 and perfect["R²"] == 1
    assert regression_metrics(y, np.full_like(y, y.mean()))["R²"] == pytest.approx(0)


def test_metrics_known_values():
    m = regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0]))
    assert m["RMSE"] == pytest.approx(np.sqrt(2 / 3))
    assert m["MAE"] == pytest.approx(2 / 3)
    assert m["R²"] == pytest.approx(0.0)
