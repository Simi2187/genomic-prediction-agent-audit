
import numpy as np
from scipy.linalg import pinv

def fit_predict(X_train, y_train, X_new):
    alpha = 100.0
    XtX = X_train.T @ X_train + alpha * np.eye(X_train.shape[1])
    Xty = X_train.T @ y_train
    beta = pinv(XtX) @ Xty
    return X_new @ beta
