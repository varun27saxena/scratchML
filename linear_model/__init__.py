"""Linear models implemented from scratch with NumPy.

Re-exports the public estimators and helpers so they can be imported
directly from the package, e.g. ``from linear_model import LogisticRegressionSGD``.
"""

from linear_model.linear_regression import (
    SimpleLinearRegression,
    MultipleLinearRegression,
)
from linear_model.gradient_descent import (
    BatchGradientDescent,
    StochasticGradientDescent,
    MiniBatchGradientDescent,
)
from linear_model.ridge_regularization import (
    RidgeOLS,
    RidgeSGD,
)
from linear_model.logistic_regression import (
    Perceptron,
    LogisticRegressionSGD,
    SoftmaxRegressionSGD,
    step,
    sigmoid,
    softmax,
)

__all__ = [
    # linear_regression
    "SimpleLinearRegression",
    "MultipleLinearRegression",
    # gradient_descent
    "BatchGradientDescent",
    "StochasticGradientDescent",
    "MiniBatchGradientDescent",
    # ridge_regularization
    "RidgeOLS",
    "RidgeSGD",
    # logistic_regression
    "Perceptron",
    "LogisticRegressionSGD",
    "SoftmaxRegressionSGD",
    "step",
    "sigmoid",
    "softmax",
]
