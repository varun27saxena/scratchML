import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression, Ridge as SkRidge

from scratchml.linear_model.ridge_regularization import RidgeOLS,RidgeSGD


@pytest.fixture
def reg_data():
    return make_regression(n_samples=200, n_features=5, noise=10, random_state=42)


def test_ridge_alpha0_equals_ols(reg_data):
    # Ridge with NO penalty is just ordinary least squares -> must match exactly
    X, y = reg_data
    ours = RidgeOLS(alpha=0).fit(X, y)
    ols = LinearRegression().fit(X, y)
    np.testing.assert_allclose(ours.coef_, ols.coef_, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ours.intercept_, ols.intercept_, atol=1e-6)


def test_ridge_matches_sklearn_ridge(reg_data):
    # same alpha -> should match sklearn's Ridge (modest tol: different solver)
    X, y = reg_data
    ours = RidgeOLS(alpha=1.0).fit(X, y)
    sk = SkRidge(alpha=1.0).fit(X, y)
    np.testing.assert_allclose(ours.coef_, sk.coef_, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(ours.intercept_, sk.intercept_, atol=1e-3)


def test_ridge_predict_matches_sklearn(reg_data):
    X, y = reg_data
    ours = RidgeOLS(alpha=1.0).fit(X, y)
    sk = SkRidge(alpha=1.0).fit(X, y)
    np.testing.assert_allclose(ours.predict(X), sk.predict(X), rtol=1e-3, atol=1e-3)


def test_higher_alpha_shrinks_weights(reg_data):
    # the WHOLE POINT of ridge: more penalty -> smaller weight magnitudes
    X, y = reg_data
    small_penalty = RidgeOLS(alpha=0.1).fit(X, y)
    large_penalty = RidgeOLS(alpha=100.0).fit(X, y)
    assert np.linalg.norm(large_penalty.coef_) < np.linalg.norm(small_penalty.coef_)
    
def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot    

# ---------- RidgeGD (stochastic) ----------

def test_ridgegd_fits_well(reg_data):
    np.random.seed(42)                      # RidgeGD uses np.random -> seed so it's repeatable
    X, y = reg_data
    model = RidgeSGD(epochs=100, alpha=0.0, learning_rate=0.001).fit(X, y)
    assert r2(y, model.predict(X)) > 0.9    # quality check — SGD only approximates


def test_ridgegd_regularization_shrinks_weights(reg_data):
    X, y = reg_data
    np.random.seed(42)                      # same seed for both -> only alpha differs
    light = RidgeSGD(epochs=100, alpha=0.0, learning_rate=0.001).fit(X, y)
    np.random.seed(42)
    heavy = RidgeSGD(epochs=100, alpha=5.0, learning_rate=0.001).fit(X, y)
    assert np.linalg.norm(heavy.coef_) < np.linalg.norm(light.coef_)