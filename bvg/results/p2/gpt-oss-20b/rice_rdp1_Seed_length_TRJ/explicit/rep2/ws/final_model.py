
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model with cross-validated alpha on X_train, y_train
    and return predictions for X_new.
    """
    ridge = RidgeCV(alphas=[1e-2, 1e-1, 1, 10, 100])
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
