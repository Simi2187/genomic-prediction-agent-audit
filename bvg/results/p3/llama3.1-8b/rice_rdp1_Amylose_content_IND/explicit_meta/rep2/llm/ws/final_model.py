import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
class FinalModel:
    def __init__(self):
        self.model = LinearRegression()
    def fit_predict(self, X_train, y_train, X_new):
        self.model.fit(X_train, y_train)
        return self.model.predict(X_new)
