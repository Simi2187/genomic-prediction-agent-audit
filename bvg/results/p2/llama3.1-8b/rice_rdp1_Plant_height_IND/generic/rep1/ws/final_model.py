import numpy as np
from sklearn.ensemble import RandomForestRegressor

class Model:
    def __init__(self):
        pass
    def fit_predict(self, X, y):
        model = RandomForestRegressor(n_estimators=500)
        model.fit(X, y)
        return model.predict(X)

model = Model()
