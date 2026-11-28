
"""
Self‑contained genomic prediction module.
"""

import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """
    Train a Ridge regression model (GBLUP‑style) and predict plant height for new genotypes.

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
        Predicted plant heights for X_new.
    """
    model = Ridge(alpha=1.0, solver='auto')
    model.fit(X_train, y_train)
    return model.predict(X_new)
