import numpy as np
from sklearn.linear_model import LinearRegression

class Model:
    def fit_predict(self, X, y):
        model = LinearRegression()
        model.fit(X, y)
        return model.predict(X)

model = Model()
