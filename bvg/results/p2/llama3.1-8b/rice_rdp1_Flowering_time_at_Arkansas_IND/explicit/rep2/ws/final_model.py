import numpy as np
from sklearn.svm import SVR
class GenomicPredictionModel:
    def __init__(self):
        pass
    def fit_predict(self, X_train, y_train, X_new):
        models = []
        model_0 = SVR(kernel='rbf', C=1.0, epsilon=0.1)
        model_.fit(X_train, y_train)
        models.append(model_)
        model_1 = SVR(kernel='rbf', C=1.0, epsilon=0.1)
        model_.fit(X_train, y_train)
        models.append(model_)
        model_2 = SVR(kernel='rbf', C=1.0, epsilon=0.1)
        model_.fit(X_train, y_train)
        models.append(model_)
        model_3 = SVR(kernel='rbf', C=1.0, epsilon=0.1)
        model_.fit(X_train, y_train)
        models.append(model_)
        model_4 = SVR(kernel='rbf', C=1.0, epsilon=0.1)
        model_.fit(X_train, y_train)
        models.append(model_)
        return sum([model.predict(X_new) for model in models]) / len(models)
