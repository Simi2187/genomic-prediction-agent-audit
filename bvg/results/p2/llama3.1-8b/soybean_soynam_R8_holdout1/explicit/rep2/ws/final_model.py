import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.feature_selection import SelectKBest, f_regression
class Model:
    def __init__(self):
        self.selector = SelectKBest(f_regression, k=100)
        self.model = LinearRegression()
    def fit_predict(self, X_train, y_train):
        X_train_selected = self.selector.fit_transform(X_train, y_train)
        self.model.fit(X_train_selected, y_train)
        return self.model.predict(X_train_selected)
