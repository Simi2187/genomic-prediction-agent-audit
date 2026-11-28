import numpy as np
from sklearn.ensemble import RandomForestRegressor
class RandomForestModel:
    def __init__(self):
        self.rf = RandomForestRegressor(n_estimators=100, random_state=42)
    def fit(self, X_train, y_train):
        self.rf.fit(X_train, y_train)
    def predict(self, X_new):
        return self.rf.predict(X_new)
