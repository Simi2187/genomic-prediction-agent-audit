import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestRegressor as sklearn_RandomForestRegressor
class RandomForestRegressor:
    def __init__(self, n_estimators=100, random_state=42):
        self.n_estimators = n_estimators
        self.random_state = random_state
    def fit(self, X, y):
        self.model = sklearn_RandomForestRegressor(n_estimators=self.n_estimators, random_state=self.random_state)
        self.model.fit(X, y)
    def predict(self, X):
        return self.model.predict(X)
def fit_predict(X_train, y_train, X_new):
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
