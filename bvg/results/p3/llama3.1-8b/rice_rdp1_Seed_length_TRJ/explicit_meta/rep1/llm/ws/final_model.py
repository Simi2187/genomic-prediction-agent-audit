import numpy as np
import pickle
import sklearn
from sklearn.ensemble import RandomForestRegressor
class Model:
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)
    def predict(self, X_new):
        return self.model.predict(X_new)

model = Model()
model.fit(X_train, y_train)
