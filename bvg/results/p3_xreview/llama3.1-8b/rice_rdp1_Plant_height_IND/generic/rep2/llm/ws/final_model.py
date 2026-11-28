import numpy as np
from sklearn.linear_model import Lasso
class GenomicPredictionModel:
    def __init__(self):
        self.model = Lasso(random_state=42)
    def fit_predict(self, X_train, y_train, X_new):
        self.model.fit(X_train, y_train)
        return self.model.predict(X_new)
