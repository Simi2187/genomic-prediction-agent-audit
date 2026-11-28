import numpy as np
from sklearn.ensemble import RandomForestRegressor

class Model:
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)

    def fit_predict(self, X_train, y_train, X_new):
        self.model.fit(X_train, y_train)
        return self.model.predict(X_new)

model = Model()

def fit_predict(X_train, y_train, X_new):
    return model.fit_predict(X_train, y_train, X_new)