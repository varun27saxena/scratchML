import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.linear_model import Perceptron as SkPerceptron
from scratchml.linear_model.logistic_regression import Perceptron, step, sigmoid
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression as SkLogReg
from scratchml.linear_model.logistic_regression import LogisticRegressionSGD

@pytest.fixture
def clf_data():
    X, y = make_classification(
        n_samples=200, n_features=5, n_informative=3,
        n_redundant=0, random_state=42,
    )
    return X, y

@pytest.fixture
def separable_data():

    X, y = make_blobs(
        n_samples=200,
        centers=[[-5, -5], [5, 5]],
        cluster_std=1.0,
        random_state=42,
    )
    return X, y


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def test_perceptron_fits_separable_data(separable_data):
    np.random.seed(42)                     
    X, y = separable_data
    model = Perceptron(epochs=1000, learning_rate=0.1, func=step).fit(X, y)    
    assert accuracy(y, model.predict(X)) > 0.95  


def test_perceptron_predict_outputs_valid_labels(separable_data):
    np.random.seed(0)
    X, y = separable_data
    model = Perceptron(epochs=1000, learning_rate=0.1, func=step).fit(X, y)    
    preds = model.predict(X)
    assert preds.shape == y.shape                      
    assert set(np.unique(preds)).issubset({0, 1})       

def test_perceptron_accuracy_matches_sklearn(separable_data):
    np.random.seed(42)
    X, y = separable_data
    ours = Perceptron(epochs=1000, learning_rate=0.1, func=step).fit(X, y)    
    sk = SkPerceptron().fit(X, y)
    assert accuracy(y, ours.predict(X)) >= accuracy(y, sk.predict(X)) - 0.05
    
def test_sigmoid_fits_separable_data(separable_data):
    np.random.seed(42)
    X, y = separable_data
    model = Perceptron(epochs=1000, learning_rate=0.1, func=sigmoid).fit(X, y)
    assert accuracy(y, model.predict(X)) > 0.95


def test_sigmoid_matches_sklearn_logistic(separable_data):
    from sklearn.linear_model import LogisticRegression
    np.random.seed(42)
    X, y = separable_data
    ours = Perceptron(epochs=2000, learning_rate=0.1, func=sigmoid).fit(X, y)
    sk = LogisticRegression().fit(X, y)
    assert accuracy(y, ours.predict(X)) >= accuracy(y, sk.predict(X)) - 0.05
    


def test_logistic_fits_data(clf_data):
    np.random.seed(42)                 
    X, y = clf_data
    model = LogisticRegressionSGD(epochs=100, learning_rate=0.1).fit(X, y)
    assert accuracy(y, model.predict(X)) > 0.8


def test_logistic_matches_sklearn(clf_data):
    np.random.seed(42)
    X, y = clf_data
    ours = LogisticRegressionSGD(epochs=200, learning_rate=0.1).fit(X, y)
    sk = SkLogReg().fit(X, y)
    assert accuracy(y, ours.predict(X)) >= accuracy(y, sk.predict(X)) - 0.05


def test_predict_outputs_valid_labels(clf_data):
    np.random.seed(0)
    X, y = clf_data
    model = LogisticRegressionSGD(epochs=100, learning_rate=0.1).fit(X, y)
    preds = model.predict(X)
    assert preds.shape == y.shape                     
    assert set(np.unique(preds)).issubset({0, 1})         

def test_predict_proba_in_range(clf_data):
    np.random.seed(0)
    X, y = clf_data
    model = LogisticRegressionSGD(epochs=100, learning_rate=0.1).fit(X, y)
    proba = model.predict_proba(X)
    assert np.all((proba >= 0) & (proba <= 1))        