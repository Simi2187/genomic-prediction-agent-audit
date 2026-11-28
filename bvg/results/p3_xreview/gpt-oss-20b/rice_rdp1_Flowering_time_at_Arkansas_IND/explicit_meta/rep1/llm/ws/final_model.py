
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.
    Parameters
    ----------
    X_train : numpy.ndarray, shape (n_samples, n_features)
    y_train : numpy.ndarray, shape (n_samples,)
    X_new   : numpy.ndarray, shape (n_new_samples, n_features)
    Returns
    -------
    preds : numpy.ndarray, shape (n_new_samples,)
    """
    ridge = RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0])
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
