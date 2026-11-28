import numpy as np
from sklearn.linear_model import LinearRegression

class Model:
    def __init__(self):
        pass
    def fit(self, X, y):
        self.model = LinearRegression()
        self.model.fit(X, y)
    def predict(self, X):
        return self.model.predict(X)
    def fit_predict(self, X_train, y_train, X_new):
        self.fit(X_train, y_train)
        return self.predict(X_new)

model = Model()