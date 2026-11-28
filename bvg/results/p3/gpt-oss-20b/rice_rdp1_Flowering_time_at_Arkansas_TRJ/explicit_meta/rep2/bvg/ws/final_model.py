
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Train a Kernel Ridge Regression model with a linear kernel on standardized data
    and return predictions for X_new.
    Parameters
    ----------
    X_train : numpy.ndarray, shape (n_samples, n_features)
    y_train : numpy.ndarray, shape (n_samples,)
    X_new   : numpy.ndarray, shape (n_new_samples, n_features)
    Returns
    -------
    y_pred : numpy.ndarray, shape (n_new_samples,)
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    model = KernelRidge(alpha=1.0, kernel="linear")
    model.fit(X_train_scaled, y_train)
    return model.predict(X_new_scaled)
