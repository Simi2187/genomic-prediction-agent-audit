import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
class GenomicPredictionModel:
    def __init__(self):
        self.model = GradientBoostingRegressor()
    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)
    def predict(self, X_new):
        return self.model.predict(X_new)
    def fit_predict(self, X_train, y_train, X_new):
        self.fit(X_train, y_train)
        return self.predict(X_new)
