
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and return predictions for X_new.
    Parameters
    ----------
    X_train : numpy.ndarray, shape (n_samples, n_features)
    y_train : numpy.ndarray, shape (n_samples,)
    X_new   : numpy.ndarray, shape (m_samples, n_features)

    Returns
    -------
    predictions : numpy.ndarray, shape (m_samples,)
    """
    # Standardise features
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_new_s   = scaler.transform(X_new)
    # Ridge with the alpha chosen from leave‑family‑out CV
    alpha = 316.22776601683796
    model = Ridge(alpha=alpha, random_state=42)
    model.fit(X_train_s, y_train)
    return model.predict(X_new_s)
