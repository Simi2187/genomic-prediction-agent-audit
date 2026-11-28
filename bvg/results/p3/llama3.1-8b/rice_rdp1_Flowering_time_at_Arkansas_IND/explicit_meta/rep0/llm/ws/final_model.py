
import numpy as np
import pickle
from sklearn.ensemble import RandomForestRegressor

class RandomForestRegressorWrapper:
    def __init__(self):
        self.model = pickle.loads(pickle.dumps(RandomForestRegressor(n_estimators=100, random_state=42)))

    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X_new):
        return self.model.predict(X_new)

def fit_predict(X_train, y_train, X_new):
    model = RandomForestRegressorWrapper()
    model.fit(X_train, y_train)
    return model.predict(X_new)
