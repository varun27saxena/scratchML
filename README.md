# scratchml

A machine-learning library built **from scratch in pure NumPy**, mirroring the
[scikit-learn](https://scikit-learn.org/) API (`fit` / `predict`). Every
estimator is implemented from the underlying math — no ML frameworks — and is
**verified against scikit-learn** in the test suite.

This is a learning project: the goal is to *understand* each algorithm by
building it, not to replace scikit-learn in production.

---

## Why this exists

Most people use `model.fit(X, y)` without knowing what happens inside. This
library opens the box: each class is a readable implementation of the actual
optimization — the normal equation, gradient descent, the hinge-loss
subgradient — with the same interface you already know from scikit-learn.

---

## Install

```bash
git clone https://github.com/varun27saxena/scratchML.git
cd scratchML
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[test]"           # installs the package + test deps
```

`-e` (editable) links the install to the source, so edits are picked up with no
reinstall. The only runtime dependency is **NumPy**; `pytest` and
`scikit-learn` are pulled in by the `[test]` extra.

---

## Quick start

Every estimator follows the same scikit-learn pattern: **create → `fit` → `predict`.**

```python
import numpy as np
from sklearn.preprocessing import StandardScaler
from scratchml.linear_model import LogisticRegressionSGD

X = np.array([[0.5], [1.5], [3.0], [4.5], [6.0]])
y = np.array([0, 0, 0, 1, 1])

X = StandardScaler().fit_transform(X)     # scaling matters — see the gotcha below
model = LogisticRegressionSGD(epochs=1000, learning_rate=0.1)
model.fit(X, y)
print(model.predict(X))
```

---

## ⚠️ The one gotcha that will bite you: feature scaling

Every **gradient-descent** model here (all the GD variants, `RidgeSGD`, the
classifiers, `SVC`) needs **scaled features** and a **small learning rate**, or
the weights blow up to `nan`.

```python
from sklearn.preprocessing import StandardScaler
X = StandardScaler().fit_transform(X)     # do this before fitting any GD model
```

**Why:** gradient descent takes steps proportional to the feature magnitudes. If
one feature ranges 0–1 and another 0–10,000, the gradient is dominated by the
big one and a single step overshoots — each step then overshoots further, and
the values explode to infinity (`nan`) within a few iterations.

**If you see `nan` in your weights or predictions**, it's almost always one of:
1. features not scaled, or
2. `learning_rate` too high.

The **closed-form** models (`SimpleLinearRegression`, `MultipleLinearRegression`,
`RidgeOLS`) solve an equation directly and are immune to this.

---

## The models

### `scratchml.linear_model`

#### Linear Regression (closed-form)

| Class | For |
|---|---|
| `SimpleLinearRegression` | one input feature |
| `MultipleLinearRegression` | many input features |

Both minimize the sum of squared errors and solve it **exactly** (no iteration).

- **Simple** uses the closed-form slope/intercept:
  slope = Σ(xᵢ−x̄)(yᵢ−ȳ) / Σ(xᵢ−x̄)², intercept = ȳ − slope·x̄.
- **Multiple** uses the **normal equation** $w = (X^\top X)^{-1} X^\top y$
  (a bias column of 1s is prepended so the intercept is learned too), solved
  with `np.linalg.solve`.

#### Gradient Descent (iterative linear regression)

| Class | Update rule |
|---|---|
| `BatchGradientDescent` | one step using **all** samples |
| `StochasticGradientDescent` | one step per **single** sample |
| `MiniBatchGradientDescent` | one step per **small batch** |

All three minimize the mean squared error

$$\text{MSE} = \frac{1}{n}\sum_i \big(y_i - \hat{y}_i\big)^2$$

by stepping downhill along the gradient $-\frac{2}{n}X^\top(y - \hat{y})$. They
differ only in **how many samples** are used to estimate that gradient each step
— the classic trade-off between stable (batch) and fast/noisy (stochastic).

#### Ridge Regression (L2 regularization)

| Class | Technique |
|---|---|
| `RidgeOLS` | closed-form |
| `RidgeSGD` | gradient descent |

Ridge adds an **L2 penalty** on the weights to discourage large coefficients:

$$\min_w \ \sum_i (y_i - \hat{y}_i)^2 + \alpha \lVert w \rVert^2$$

- `RidgeOLS` solves $w = (X^\top X + \alpha I)^{-1} X^\top y$ — note the bias
  term is **not** penalized (the identity matrix has a 0 in its top-left slot).
- `RidgeSGD` adds `2·alpha·w` to the gradient each step.
- **`alpha`** controls the strength: bigger → simpler model, smaller weights.

#### Classification

| Class | Does |
|---|---|
| `Perceptron` | binary, the original linear classifier |
| `LogisticRegressionSGD` | binary, with probabilities (`predict_proba`) |
| `SoftmaxRegressionSGD` | **multi-class** (e.g. the 3 iris species) |

- **Logistic regression** squashes the linear score through the sigmoid
  $\sigma(z) = 1/(1+e^{-z})$ to get a probability, then updates toward the true
  label by `(y − p)·x`.
- **Softmax regression** generalizes this to many classes: `softmax` turns the
  scores into a probability distribution, and the gradient is the clean
  `(predicted − one-hot-true)` outer-producted with the input.

Helper functions `step`, `sigmoid`, and `softmax` are also exported.

### `scratchml.Non_linear_model`

#### `SVC` — Support Vector Classifier (linear, soft-margin)

A soft-margin SVM trained by **subgradient descent** on the primal objective:

$$\min_{w} \ \tfrac{1}{2}\lVert w \rVert^2 \;+\; C \sum_i \max\big(0,\; 1 - y_i (w \cdot x_i + b)\big)$$

- The first term wants a **wide margin**; the `max(0, ...)` **hinge loss**
  penalizes points that land inside the margin or on the wrong side.
- **`C`** trades off the two: large `C` → punish violations hard (narrow,
  hard-ish margin); small `C` → tolerate more (wider, softer margin).
- Labels are converted internally to **±1** (pass 0/1 or −1/+1, either works).

> **Note:** this is a *linear* SVM. Non-linear (kernel) SVMs — polynomial, RBF —
> require the *dual* formulation and are on the roadmap, not yet implemented.

---

## Usage examples

```python
from scratchml.linear_model import MultipleLinearRegression, RidgeOLS
from scratchml.Non_linear_model import SVC

# Closed-form regression — no scaling needed
MultipleLinearRegression().fit(X, y).predict(X_test)
RidgeOLS(alpha=1.0).fit(X, y).predict(X_test)

# SVM — scale first!
from sklearn.preprocessing import StandardScaler
X = StandardScaler().fit_transform(X)
SVC(epochs=100, learning_rate=0.001, C=1.0).fit(X, y).predict(X_test)
```

---

## Running the tests

Each model is checked against its scikit-learn equivalent:

```bash
pytest -q
```

---

## Project structure

```
scratchml/
    linear_model/            # models with a linear decision boundary
        linear_regression.py
        gradient_descent.py
        ridge_regularization.py
        logistic_regression.py
    Non_linear_model/        # margin / (future) kernel methods
        support_vector.py
tests/                       # scikit-learn comparison tests
pyproject.toml               # packaging
```

The layout mirrors scikit-learn: estimators are grouped into subpackages by
family, so new families (trees, neighbors, ...) slot in cleanly.

---

## Disclaimer

Built for learning. For real work, use
[scikit-learn](https://scikit-learn.org/) — it's faster, battle-tested, and far
more complete.
