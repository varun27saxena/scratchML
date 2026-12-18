import numpy as np

def step(z):
    return 1 if z >= 0 else 0

def sigmoid(z):
    z = np.clip(z, -500, 500)        
    return 1 / (1 + np.exp(-z))

def softmax(z):
    z = np.clip(z, -500, 500)
    return (np.exp(z) / np.sum(np.exp(z)))
     

class Perceptron:
    
    def __init__(self,epochs:float,learning_rate:float,func = sigmoid):
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.func = func
        self.coef_ = None
    
    def fit(self,X_train:np.ndarray,y_train:np.ndarray):
        X_train = np.asarray(X_train, dtype=float)
        X_train = np.insert(X_train, 0, 1, axis=1)
        n_samples,n_features = X_train.shape
        self.coef_ = np.ones(n_features)
        for i in range(self.epochs):
            idx = np.random.randint(n_samples)
            z = X_train[idx] @ self.coef_
            y_pred = self.func(z)
            self.coef_ = self.coef_ + (y_train[idx] - y_pred) * self.learning_rate * X_train[idx]
        return self
    
    def predict(self, X_test:np.ndarray):
        X_test = np.asarray(X_test, dtype=float)
        X_test = np.insert(X_test, 0, 1, axis=1)
        return (X_test @ self.coef_ >= 0).astype(int)   
                
class LogisticRegressionSGD:
    
    def __init__(self,epochs,learning_rate):
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.coef_ = None
    
    def fit(self,X_train:np.ndarray,y_train:np.ndarray):
        X_train = np.asarray(X_train,dtype=float)
        X_train = np.insert(X_train, 0, 1, axis=1)
        n_samples,n_features = X_train.shape
        self.coef_ = np.ones(n_features)
        
        for i in range(self.epochs):
            for j in range(n_samples):
                idx = np.random.randint(n_samples)
                z = np.dot(X_train[idx],self.coef_)
                y_pred = sigmoid(z)
                error = y_train[idx] - y_pred
                self.coef_ = self.coef_ + self.learning_rate*(X_train[idx]*error)
        
        return self        
                
    def predict(self, X_test):
        X_test = np.asarray(X_test, dtype=float)
        X_test = np.insert(X_test, 0, 1, axis=1)
        return (X_test @ self.coef_ >= 0).astype(int)    
    
    def predict_proba(self, X_test):
        X_test = np.asarray(X_test, dtype=float)
        X_test = np.insert(X_test, 0, 1, axis=1)
        return sigmoid(X_test @ self.coef_)                          
    
class SoftmaxRegressionSGD:
    
    def __init__(self,epochs,learning_rate):
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.coef_ = None
    
    def fit(self,X_train:np.ndarray,y_train:np.ndarray):
        X_train = np.asarray(X_train,dtype=float)
        X_train = np.insert(X_train, 0, 1, axis=1)
        n_samples, n_features = X_train.shape
        n_classes = len(np.unique(y_train))          
        self.coef_ = np.zeros((n_classes, n_features))
        
        for i in range(self.epochs):
            for j in range(n_samples):
                 idx = np.random.randint(n_samples)
                 z = self.coef_ @ X_train[idx] 
                 y_pred = softmax(z)
                 y_hot = np.zeros(n_classes)
                 y_hot[y_train[idx]] = 1
                 grad_z = y_pred - y_hot                    
                 grad = np.outer(grad_z, X_train[idx])     
                 self.coef_ = self.coef_ - self.learning_rate * grad
       
        return self     
    
    def predict(self, X_test):
        X_test = np.asarray(X_test, dtype=float)
        X_test = np.insert(X_test, 0, 1, axis=1)   
        scores = X_test @ self.coef_.T             
        return np.argmax(scores, axis=1)    
        