
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

class FinalModel:
    def __init__(self):
        self.model = Ridge(alpha=1.0, fit_intercept=True)
        self.scaler = StandardScaler()
        self.coefficients = [-0.06192206 -0.0065102   0.16021729 ... -0.10481916  0.22589149
  0.01512665]
        self.intercept = -0.03988911956548691
    
    def fit(self, X):
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.coefficients = self.model.coef_
        self.intercept = self.model.intercept_
    
    def predict(self, X_new):
        X_scaled = self.scaler.transform(X_new)
        return self.model.predict(X_scaled)
