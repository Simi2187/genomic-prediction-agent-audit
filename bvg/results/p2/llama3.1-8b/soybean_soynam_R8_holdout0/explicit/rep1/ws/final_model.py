import numpy as np
from sklearn.neural_network import MLPRegressor
class SoybeanModel:
    def __init__(self):
        self.mlp = MLPRegressor()
    def fit_predict(self, X, y):
        self.mlp.fit(X, y)
        return self.mlp.predict(X)

model = SoybeanModel()
def fit_predict(X_train, y_train, X_new):
    model.fit_predict(X_train, y_train)
    return model.mlp.predict(X_new)

fit_predict(X_train, y_train, X_test)
