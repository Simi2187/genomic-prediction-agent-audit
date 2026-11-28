import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
class FinalModel:
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)
    def predict(self, X_new):
        return self.model.predict(X_new)
    def fit_predict(self, X_train, y_train, X_new):
        self.fit(X_train, y_train)
        return self.predict(X_new)
final_model = FinalModel()
