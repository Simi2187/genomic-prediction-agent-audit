import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import f_regression
class Model:
    def __init__(self):
        self.model = LinearRegression()
        self.select = SelectKBest(f_regression, k=100)
    def fit_predict(self, X_train, y_train, X_new):
        X_train_selected = self.select.fit_transform(X_train, y_train)
        self.model.fit(X_train_selected, y_train)
        return self.model.predict(self.select.transform(X_new))
