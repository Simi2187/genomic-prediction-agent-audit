import numpy as np
from sklearn.linear_model import Ridge

class Model:
    def fit_predict(self, X, y):
        model = Ridge(alpha=0.0001)
        model.fit(X, y)
        return model.predict(X)

model = Model()
