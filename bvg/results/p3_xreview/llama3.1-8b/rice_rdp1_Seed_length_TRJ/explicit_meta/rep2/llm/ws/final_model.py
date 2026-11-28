import numpy as np
from sklearn.linear_model import Ridge
from scipy.stats import pearsonr
class Model:
    def __init__(self):
        self.model = Ridge()
    def fit(self, X, y):
        self.model.fit(X, y)
    def predict(self, X):
        return self.model.predict(X)
    def fit_predict(self, X_train, y_train, X_new):
        self.fit(X_train, y_train)
        return self.predict(X_new)
