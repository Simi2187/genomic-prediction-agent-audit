import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

class Model:
    def __init__(self):
        self.model = ElasticNet(alpha=0.1, l1_ratio=0.1, fit_intercept=True, max_iter=10000)
        self.scaler = StandardScaler()

    def fit(self, X_train, y_train):
        self.scaler.fit(X_train)
        self.model.fit(self.scaler.transform(X_train), y_train)

    def predict(self, X_new):
        return self.model.predict(self.scaler.transform(X_new))

    def fit_predict(self, X_train, y_train, X_new):
        self.fit(X_train, y_train)
        return self.predict(X_new)
