import numpy as np
from sklearn.linear_model import Lasso
from sklearn.model_selection import train_test_split
class GenomicPredictionModel:
    def __init__(self):
        self.model = Lasso()
    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)
    def predict(self, X_new):
        return self.model.predict(X_new)
    def fit_predict(self, X_train, y_train, X_new):
        self.fit(X_train, y_train)
        return self.predict(X_new)
    def __getattr__(self, name):
        return self
def evaluate_model(X_train, y_train, X_test, y_test):
    model = GenomicPredictionModel()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return np.corrcoef(y_pred, y_test)[0, 1]
