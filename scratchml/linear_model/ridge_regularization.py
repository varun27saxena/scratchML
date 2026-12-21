import numpy as np

class RidgeOLS:
    """Ridge regression (L2-regularized) solved in closed form.

    Minimizes ``sum((y - Xw)**2) + alpha * ||w||**2`` via the regularized
    normal equation ``w = (X.T X + alpha*I)^-1 X.T y``. The bias term is not
    penalized (the identity has a 0 in its top-left slot). Larger ``alpha``
    shrinks the coefficients toward zero. No scaling needed (closed form).
    """


    def __init__(self,alpha):
        self.coef_ = None
        self.intercept_ = None
        self.alpha = alpha
    
    def fit(self,X_train:np.ndarray,y_train:np.ndarray):
        X_train = np.asarray(X_train,dtype=float)
        y_train = np.asarray(y_train,dtype=float)
        n_samples = X_train.shape[0]
        X_train = np.hstack([np.ones((n_samples, 1)), X_train])
        I = np.identity(X_train.shape[1]) 
        I[0, 0] = 0 
        w = np.linalg.solve(X_train.T @ X_train + self.alpha * I, X_train.T @ y_train)
        self.intercept_ = w[0]
        self.coef_ = w[1:]
        return self
    
    def predict(self,X_test:np.ndarray):
        X_test = np.asarray(X_test, dtype=float)
        return X_test @ self.coef_ + self.intercept_
    
class RidgeSGD:
    """Ridge regression (L2-regularized) trained by stochastic gradient descent.

    Same objective as :class:`RidgeOLS`, but solved iteratively: each step adds
    ``2*alpha*w`` to the plain least-squares gradient. Needs scaled features and
    a small ``learning_rate`` or the weights diverge to ``nan``.
    """


    def __init__(self,epochs:float = 100,alpha:float = 1,learning_rate:float = 0.01):
        self.epochs = epochs
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.coef_ = None
        self.intercept_ = None
    
    def fit(self,X_train:np.ndarray,y_train:np.ndarray):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float)
        n_samples, n_features = X_train.shape
        self.coef_ = np.zeros(n_features)
        self.intercept_ = 0.0
                
        for i in range(self.epochs):
            for j in range(n_samples):
                idx = np.random.randint(n_samples)
                y_pred = np.dot(self.coef_,X_train[idx]) + self.intercept_
                error = y_pred - y_train[idx]      
                intercept_der = 2 * error
                coef_der = 2 * error * X_train[idx] + 2 * self.alpha * self.coef_               
                self.intercept_ = self.intercept_ - self.learning_rate * intercept_der
                self.coef_ = self.coef_ - self.learning_rate * coef_der
        return self        
    
    def predict(self,X_test:np.ndarray):
        X_test = np.asarray(X_test, dtype=float)
        return X_test @ self.coef_ + self.intercept_ 