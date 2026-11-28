import numpy as np
from sklearn.ensemble import RandomForestRegressor
class Model:
    def __init__(self):
        self.rf = RandomForestRegressor(n_estimators=100, random_state=42)
    def fit_predict(self, X_train, y_train, X_new):
        self.rf.fit(X_train, y_train)
        return self.rf.predict(X_new)
