import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
class FinalModel:
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
    def fit_predict(self, X_train, y_train, X_new):
        self.model.fit(X_train, y_train)
        return self.model.predict(X_new)
final_model = FinalModel()
