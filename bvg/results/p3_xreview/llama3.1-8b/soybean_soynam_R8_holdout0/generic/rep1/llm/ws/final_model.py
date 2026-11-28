import numpy as np
from sklearn.linear_model import RidgeCV
class Model:
    def __init__(self):
        self.model = RidgeCV(alphas=np.logspace(-3, 3, 7))
    def fit(self, X, y):
        self.model.fit(X, y)
    def predict(self, X):
        return self.model.predict(X)
def fit_predict(X_train, y_train, X_new):
    model = Model()
    model.fit(X_train, y_train)
    return model.predict(X_new)
