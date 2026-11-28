import numpy as np
import pickle
import sklearn
from sklearn.ensemble import RandomForestRegressor
class Model:
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
    def fit_predict(self, X_train, y_train, X_new):
        self.model.fit(X_train, y_train)
        return self.model.predict(X_new)

def load_model():
    model = Model()
    return model
