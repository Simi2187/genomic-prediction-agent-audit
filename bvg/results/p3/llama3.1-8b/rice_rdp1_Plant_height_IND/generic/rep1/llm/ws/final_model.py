import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

class Model:
    def __init__(self):
        pass
    def fit_predict(self, X, y):
        model = GradientBoostingRegressor(learning_rate=0.1, n_estimators=100)
        model.fit(X, y)
        return model.predict(X)

model = Model()
