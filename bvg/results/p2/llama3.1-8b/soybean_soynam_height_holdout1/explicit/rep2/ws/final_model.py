import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

class Model:
    def __init__(self):
        pass
    def fit_predict(self, X_train, y_train, X_new):
        model = LinearRegression()
        model.fit(X_train, y_train)
        return model.predict(X_new)
model = Model()
class Model:
    def __init__(self):
        pass
    def fit_predict(self, X_train, y_train, X_new):
        model = LinearRegression()
        model.fit(X_train, y_train)
        return model.predict(X_new)

model = Model()

from sklearn.linear_model import LinearRegression
def fit_predict(X_train, y_train, X_new):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model.predict(X_new)
