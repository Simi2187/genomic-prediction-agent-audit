
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    """
    Train a ridge regression model on X_train, y_train
    and return predictions for X_new.

    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, n_features)
    y_train : np.ndarray, shape (n_samples,)
    X_new   : np.ndarray, shape (m_samples, n_features)

    Returns
    -------
    preds : np.ndarray, shape (m_samples,)
    """
    # Standardize features then fit ridge
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(X_train, y_train)
    return model.predict(X_new)
