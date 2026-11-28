import numpy as np
from sklearn.ensemble import RandomForestRegressor

class Model:
    def __init__(self):
        self.model = None
    def fit(self, X, y):
        self.model = RandomForestRegressor(n_estimators=500)
        self.model.fit(X, y)
    def predict(self, X):
        return self.model.predict(X)
    def fit_predict(self, X_train, y_train, X_new):
        self.fit(X_train, y_train)
        return self.model.predict(X_new)

model = Model()
