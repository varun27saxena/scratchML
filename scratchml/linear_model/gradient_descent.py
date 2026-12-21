import numpy as np

class BatchGradientDescent:
    """Linear regression via batch gradient descent (all samples per step).

    Minimizes mean squared error. Most stable of the three GD variants, but
    every step touches the whole dataset. Needs scaled features and a small
    ``learning_rate`` or the weights diverge to ``nan``.
    """


    def __init__(self,epochs : int = 1000,learning_rate : float = 0.01):
        self.coef_ = None
        self.intercept_ = None
        self.epochs = epochs
        self.learning_rate = learning_rate
    
    def fit(self,X_train:np.ndarray,y_train:np.ndarray):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float)
        n_samples, n_features = X_train.shape
        self.coef_ = np.zeros(n_features)
        self.intercept_ = 0.0
        
        for i in range(self.epochs):
            y_pred = np.dot(X_train, self.coef_) + self.intercept_           
            coef_der = -2 * ((np.dot((y_train - y_pred),X_train))/X_train.shape[0])
            intercept_der = -2 * np.mean(y_train - y_pred)
            self.coef_ = self.coef_ - (self.learning_rate * coef_der)
            self.intercept_ = self.intercept_ - (self.learning_rate * intercept_der)
        
        return self  
    
    def predict(self, X_test):
        X_test = np.asarray(X_test, dtype=float)
        return np.dot(X_test,self.coef_) + self.intercept_  
    
class StochasticGradientDescent:
    """Linear regression via stochastic gradient descent (one sample per step).

    Updates from a single random sample at a time: fast and able to escape
    shallow spots, but the path is noisy. Needs scaled features and a small
    ``learning_rate`` or the weights diverge to ``nan``.
    """


    def __init__(self,epochs : int = 1000,learning_rate:float = 0.01):
            self.coef_ = None
            self.intercept_ = None
            self.epochs = epochs
            self.learning_rate = learning_rate
        
    def fit(self,X_train:np.ndarray,y_train:np.ndarray):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float)
        n_samples, n_features = X_train.shape
        self.coef_ = np.zeros(n_features)
        self.intercept_ = 0.0
            
        for i in range(self.epochs):
            for j in range(X_train.shape[0]):
                idx = np.random.randint(n_samples)
                y_pred = np.dot(self.coef_,X_train[idx]) + self.intercept_
                intercept_der = -2 * ((y_train[idx] - y_pred))
                coef_der = -2 * (np.dot((y_train[idx] - y_pred),X_train[idx]))
                self.coef_ = self.coef_ - (self.learning_rate * coef_der)
                self.intercept_ = self.intercept_ - (self.learning_rate * intercept_der)
        return self  
        
    def predict(self, X_test):
            X_test = np.asarray(X_test, dtype=float)
            return np.dot(X_test,self.coef_) + self.intercept_  
        

class MiniBatchGradientDescent:
    """Linear regression via mini-batch gradient descent (a batch per step).

    Each step uses ``batch_size`` samples - a middle ground between batch
    (stable) and stochastic (fast). Needs scaled features and a small
    ``learning_rate`` or the weights diverge to ``nan``.
    """


    def __init__(self,epochs : int = 1000,learning_rate:float = 0.01,batch_size: int = 10):
        self.coef_ = None
        self.intercept_ = None
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
            
    def fit(self,X_train:np.ndarray,y_train:np.ndarray):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float)
        n_samples, n_features = X_train.shape
        self.coef_ = np.zeros(n_features)
        self.intercept_ = 0.0
            
        for i in range(self.epochs):
            for j in range((X_train.shape[0]//self.batch_size)):
                start = j * self.batch_size
                end   = start + self.batch_size
                X_batch = X_train[start:end]
                y_batch = y_train[start:end]
                
                y_pred = np.dot(X_batch, self.coef_) + self.intercept_ 
                intercept_der = -2 * np.mean(y_batch - y_pred)
                coef_der = -2 * (np.dot((y_batch - y_pred), X_batch) / X_batch.shape[0])
                self.coef_ = self.coef_ - (self.learning_rate * coef_der)
                self.intercept_ = self.intercept_ - (self.learning_rate * intercept_der)
        return self  
        
    def predict(self, X_test):
            X_test = np.asarray(X_test, dtype=float)
            return np.dot(X_test,self.coef_) + self.intercept_  
            