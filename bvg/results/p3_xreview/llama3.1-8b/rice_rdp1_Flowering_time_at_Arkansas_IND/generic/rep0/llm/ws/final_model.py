import numpy as np
from sklearn import svm
class Model:
    def __init__(self):
        self.model = svm.SVR()
    def fit(self, X, y):
        self.model.fit(X, y)
    def predict(self, X):
        return self.model.predict(X)
def fit_predict(X_new, y_new):
    model = Model()
    model.fit(X_new, y_new)
    return model.predict(X_new)
