
"""
Self‑contained genomic prediction module.
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """
    Train a RandomForestRegressor on the provided training data and predict on new data.

    Parameters
    ----------
    X_train : np.ndarray
        Training genotypes (n_samples, n_markers).
    y_train : np.ndarray
        Training phenotypes (n_samples,).
    X_new : np.ndarray
        New genotypes to predict (n_new_samples, n_markers).

    Returns
    -------
    np.ndarray
        Predicted phenotypes for X_new.
    """
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model.predict(X_new)
