import numpy as np


class SimpleLinearRegression:
    """
    This class implements simple linear regression 
    that is used when we have sort of linear data,
    1 input column and 1 output column
    
    Technique used :- OLS
    """
    
    def __init__(self):
        self.coef_ = None
        self.intercept_ = None
    
    def fit(self,X_train : np.ndarray,y_train:np.ndarray):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float)
        x_centered = X_train - X_train.mean()
        num = np.dot(x_centered,(y_train - np.mean(y_train)))
        den = np.dot(x_centered,x_centered)
        self.coef_ = num / den
        self.intercept_ = np.mean(y_train) - (self.coef_ * np.mean(X_train))
        
        return self
   
    def predict(self,X_test:np.ndarray):
        X_test = np.asarray(X_test, dtype=float)
        return np.dot(X_test,self.coef_) + self.intercept_
    
class MultipleLinearRegression:
    """
        This class implements multiple linear regression 
        that is used when we have n-dimensional sort of linear data
        
        Technique used :- OLS
        """
    def __init__(self):
        self.coef_ = None
        self.intercept_ = None
        
    def fit(self,X_train : np.ndarray,y_train:np.ndarray):
        X_train = np.asarray(X_train,dtype=float)
        y_train = np.asarray(y_train,dtype=float)
        X_train = np.hstack((np.ones((X_train.shape[0], 1)), X_train))

        w = np.linalg.solve(X_train.T @ X_train, X_train.T @ y_train)
        self.intercept_ = w[0]
        self.coef_ = w[1:]
        return self
    
    def predict(self,X_test : np.ndarray):
        X_test = np.asarray(X_test, dtype=float)
        return X_test @ self.coef_ + self.intercept_