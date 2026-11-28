import numpy as np
from sklearn.linear_model import LinearRegression

class GenomicPredictionModel:
    def fit_predict(self, X_train, y_train, X_new):
        model = LinearRegression()
        model.fit(X_train, y_train)
        return model.predict(X_new)

final_model = GenomicPredictionModel()