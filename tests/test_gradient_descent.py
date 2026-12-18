import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression as SkLinearRegression

from scratchml.linear_model.gradient_descent import BatchGradientDescent, StochasticGradientDescent, MiniBatchGradientDescent


@pytest.fixture
def reg_data():
    return make_regression(n_samples=200, n_features=5, noise=10, random_state=42)


def r2(y_true, y_pred):                      
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot


# ---------- Batch GD ----------

def test_batch_coef_close_to_sklearn(reg_data):
    X, y = reg_data
    gd = BatchGradientDescent(epochs=2000, learning_rate=0.1).fit(X, y)
    sk = SkLinearRegression().fit(X, y)
    np.testing.assert_allclose(gd.coef_, sk.coef_, rtol=1e-2, atol=1e-2)  # LOOSE
    np.testing.assert_allclose(gd.intercept_, sk.intercept_, atol=1e-1)   # atol: intercept ~0


def test_batch_predictions_close(reg_data):
    X, y = reg_data
    gd = BatchGradientDescent(epochs=2000, learning_rate=0.1).fit(X, y)
    sk = SkLinearRegression().fit(X, y)
    np.testing.assert_allclose(gd.predict(X), sk.predict(X), rtol=1e-2, atol=1.0)


# ---------- Stochastic GD ----------

def test_sgd_fits_well(reg_data):
    np.random.seed(42)                       # make the stochastic test repeatable
    X, y = reg_data
    sgd = StochasticGradientDescent(epochs=50, learning_rate=0.01).fit(X, y)
    assert r2(y, sgd.predict(X)) > 0.95      # quality check, not weight-matching
    
# ---------- MiniBatch GD ----------

def test_minibatch_predictions_close(reg_data):
    X, y = reg_data
    gd = MiniBatchGradientDescent(epochs=2000, learning_rate=0.1, batch_size=32).fit(X, y)
    sk = SkLinearRegression().fit(X, y)
    np.testing.assert_allclose(gd.predict(X), sk.predict(X), rtol=1e-2, atol=2.0)


def test_minibatch_fits_well(reg_data):
    X, y = reg_data
    gd = MiniBatchGradientDescent(epochs=2000, learning_rate=0.1, batch_size=32).fit(X, y)
    assert r2(y, gd.predict(X)) > 0.95    