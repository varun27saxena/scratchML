import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression as SkLinearRegression

from scratchml.linear_model.linear_regression import SimpleLinearRegression, MultipleLinearRegression


# ---------- MultipleLinearRegression ----------

def test_mlr_coef_and_intercept_match_sklearn():
    # Arrange: 5-feature regression data with a fixed seed
    X, y = make_regression(n_samples=100, n_features=5, noise=10, random_state=42)
    # Act: fit yours and sklearn's on the same data
    ours = MultipleLinearRegression().fit(X, y)
    sk = SkLinearRegression().fit(X, y)
    # Assert: the learned weights agree within tolerance
    np.testing.assert_allclose(ours.coef_, sk.coef_, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ours.intercept_, sk.intercept_, rtol=1e-6, atol=1e-6)


def test_mlr_predict_matches_sklearn():
    X, y = make_regression(n_samples=100, n_features=5, noise=10, random_state=42)
    ours = MultipleLinearRegression().fit(X, y)
    sk = SkLinearRegression().fit(X, y)
    np.testing.assert_allclose(ours.predict(X), sk.predict(X), rtol=1e-6, atol=1e-6)


# ---------- SimpleLinearRegression ----------

def test_simple_lr_matches_sklearn():
    # SimpleLR takes ONE feature. make_regression gives X as shape (n, 1),
    # but your SimpleLR expects a 1-D array, so flatten it with .ravel().
    X, y = make_regression(n_samples=100, n_features=1, noise=10, random_state=42)
    ours = SimpleLinearRegression().fit(X.ravel(), y)
    sk = SkLinearRegression().fit(X, y)   # sklearn wants the 2-D X
    # sklearn's coef_ is an array [w]; yours is a scalar — compare to sk.coef_[0]
    np.testing.assert_allclose(ours.coef_, sk.coef_[0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ours.intercept_, sk.intercept_, rtol=1e-6, atol=1e-6)