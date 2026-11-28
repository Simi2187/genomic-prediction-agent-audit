import numpy as np
from sklearn.linear_model import Ridge

class Model:
    def __init__(self):
        self.model = Ridge(alpha=1.0)
    def fit_predict(self, X, y):
        self.model.fit(X, y)
        return self.model.predict(X)

model = Model()
