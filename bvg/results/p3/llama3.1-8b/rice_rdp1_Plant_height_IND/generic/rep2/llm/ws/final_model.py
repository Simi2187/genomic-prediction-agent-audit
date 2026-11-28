import numpy as np
from sklearn.linear_model import ElasticNet
class GenomicPredictionModel:
    def __init__(self):
        self.model = ElasticNet(alpha=0.1, l1_ratio=0.5)
    def fit_predict(self, X_train, y_train, X_new):
        self.model.fit(X_train, y_train)
        return self.model.predict(X_new)
