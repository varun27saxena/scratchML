import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from scratchml.linear_model.logistic_regression import SoftmaxRegressionSGD, softmax


@pytest.fixture
def iris_data():
    X, y = load_iris(return_X_y=True)
    X = StandardScaler().fit_transform(X)        # scale -> GD behaves
    return train_test_split(X, y, test_size=0.2, random_state=42)


# --- the softmax function itself ---

def test_softmax_sums_to_one():
    p = softmax(np.array([2.0, 1.0, 0.1]))
    assert np.isclose(p.sum(), 1.0)
    assert np.all(p > 0)

def test_softmax_equal_logits():
    p = softmax(np.array([0.0, 0.0, 0.0]))
    np.testing.assert_allclose(p, [1/3, 1/3, 1/3])


# --- the classifier ---

def test_coef_shape(iris_data):
    X_train, _, y_train, _ = iris_data
    np.random.seed(0)
    model = SoftmaxRegressionSGD(epochs=50, learning_rate=0.1).fit(X_train, y_train)
    assert model.coef_.shape == (3, 5)        # 3 classes, 4 features + bias

def test_predict_output(iris_data):
    X_train, X_test, y_train, y_test = iris_data
    np.random.seed(0)
    model = SoftmaxRegressionSGD(epochs=50, learning_rate=0.1).fit(X_train, y_train)
    preds = model.predict(X_test)
    assert preds.shape == y_test.shape
    assert set(np.unique(preds)).issubset({0, 1, 2})

def test_accuracy_on_iris(iris_data):
    X_train, X_test, y_train, y_test = iris_data
    np.random.seed(0)
    model = SoftmaxRegressionSGD(epochs=100, learning_rate=0.1).fit(X_train, y_train)
    acc = (model.predict(X_test) == y_test).mean()
    assert acc > 0.9

def test_matches_sklearn_accuracy(iris_data):
    X_train, X_test, y_train, y_test = iris_data
    np.random.seed(0)
    mine = SoftmaxRegressionSGD(epochs=100, learning_rate=0.1).fit(X_train, y_train)
    my_acc = (mine.predict(X_test) == y_test).mean()

    sk = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    sk_acc = (sk.predict(X_test) == y_test).mean()

    assert my_acc >= sk_acc - 0.1