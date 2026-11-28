import numpy as np
from sklearn.linear_model import LinearRegression
class Model:
    def __init__(self):
        self.model = LinearRegression()
    def predict(self, X):
        return self.model.predict(X)
def fit_predict(model, X, y):
    model.model.fit(X, y)
    return model.model.predict(X)
def predict(model, X):
    return model.model.predict(X)
def fit(model, X, y):
    model.model.fit(X, y)
def fit_predict(model, X, y):
    model.model.fit(X, y)
    return model.model.predict(X)
def model(model):
    return model.model
def fit_predict(model, X, y):
    model.model.fit(X, y)
    return model.model.predict(X)
