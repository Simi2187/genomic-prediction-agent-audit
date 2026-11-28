
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model (alpha=1.0) on X_train, y_train
    and predict on X_new.
    
    Parameters
    ----------
    X_train : numpy.ndarray, shape (n_samples, n_features)
    y_train : numpy.ndarray, shape (n_samples,)
    X_new   : numpy.ndarray, shape (n_new_samples, n_features)
    
    Returns
    -------
    y_pred : numpy.ndarray, shape (n_new_samples,)
    """
    ridge = Ridge(alpha=1.0, random_state=42)
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
