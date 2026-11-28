import numpy as np
from sklearn.linear_model import Ridge
class Model:
    def __init__(self):
        self.model = Ridge(alpha=1.0)
    def fit_predict(self, X_train, y_train, X_new):
        self.model.fit(X_train, y_train)
        return self.model.predict(X_new)
