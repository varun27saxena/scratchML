import numpy as np


class SVC:
    """Linear soft-margin Support Vector Classifier (subgradient descent).

    Minimizes ``0.5*||w||**2 + C * sum(hinge_loss)`` where the hinge loss is
    ``max(0, 1 - y*(w.x + b))``. On each step a violating sample (margin < 1)
    gets pushed, while every sample feels the regularization pull toward zero.
    Labels are converted to +/-1 internally; the bias is folded in via a
    prepended column of 1s. Needs scaled features and a small ``learning_rate``.

    ``C`` trades margin width against violations: large C = harder margin.
    This is a *linear* SVM (no kernels yet).
    """

    def __init__(self, epochs, learning_rate, C):
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.C = C
        self.coef_ = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train)
        y_train = np.where(y_train <= 0, -1, 1)
        X_train = np.insert(X_train, 0, 1, axis=1)
       
        n_samples, n_features = X_train.shape
        self.coef_ = np.zeros(n_features)

        for _ in range(self.epochs):
            for _ in range(n_samples):
                idx = np.random.randint(n_samples)
                x_i = X_train[idx]
                y_i = y_train[idx]

                margin = y_i * (x_i @ self.coef_)

                if margin < 1:
                    coef_der = self.coef_ - self.C * y_i * x_i
                else:
                    coef_der = self.coef_

                self.coef_ -= self.learning_rate * coef_der

        return self

    def predict(self, X_test: np.ndarray):
        X_test = np.asarray(X_test, dtype=float)
        X_test = np.insert(X_test, 0, 1, axis=1)
        scores = X_test @ self.coef_
        return np.where(scores >= 0, 1, -1)
