import numpy as np
from sklearn.linear_model import BayesianRidge

def fit_predict(X_train, y_train, X_new):
    model = BayesianRidge(alpha_1=1e-3, alpha_2=1e-3, compute_score=True)
    model.fit(X_train, y_train)
    return model.predict(X_new)
