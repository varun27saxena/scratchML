"""Linear models implemented from scratch with NumPy.

Re-exports the public estimators and helpers so they can be imported
directly from the package, e.g.
``from scratchml.linear_model import LogisticRegressionSGD``.
"""

from .linear_regression import (
    SimpleLinearRegression,
    MultipleLinearRegression,
)
from .gradient_descent import (
    BatchGradientDescent,
    StochasticGradientDescent,
    MiniBatchGradientDescent,
)
from .ridge_regularization import (
    RidgeOLS,
    RidgeSGD,
)
from .logistic_regression import (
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
