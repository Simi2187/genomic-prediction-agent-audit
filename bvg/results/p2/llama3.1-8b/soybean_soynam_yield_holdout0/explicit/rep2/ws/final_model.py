
import numpy as np
from sklearn.neural_network import MLPRegressor

class Model:
    def __init__(self):
        self.model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1000)

    def fit_predict(self, X_train, y_train, X_new):
        self.model.fit(X_train, y_train)
        return self.model.predict(X_new)

model = Model()
