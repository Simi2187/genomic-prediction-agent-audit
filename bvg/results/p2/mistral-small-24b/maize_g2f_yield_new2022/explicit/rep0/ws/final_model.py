
import numpy as np
from sklearn.linear_model import BayesianRidge

def fit_predict(X_train, y_train, X_new):
    model = BayesianRidge()
    model.fit(X_train, y_train)
    return model.predict(X_new)
