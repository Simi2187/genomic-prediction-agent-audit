import numpy as np
from sklearn.linear_model import LinearRegression
class Model:
    def __init__(self):
        self.model = LinearRegression()
    def fit_predict(self, X, y):
        self.model.fit(X, y)
        return self.model.predict(X)

model = Model()
model.fit_predict(X_train, y_train)
