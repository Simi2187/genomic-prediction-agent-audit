import numpy as np
from sklearn.linear_model import Ridge

class GenomicPredictionModel:
    def fit_predict(self, X_train, y_train, X_new):
        model = Ridge(alpha=1.0)
        model.fit(X_train, y_train)
        return model.predict(X_new)

final_model = GenomicPredictionModel()