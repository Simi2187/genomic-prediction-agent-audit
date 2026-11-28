"""
Self-contained genomic prediction module.
"""

import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """
    Train a Ridge regression model on the provided training data and predict on X_new.

    Parameters
    ----------
    X_train : np.ndarray
        Training genotype matrix (samples x markers).
    y_train : np.ndarray
        Training phenotype vector.
    X_new : np.ndarray
        New genotype matrix to predict.

    Returns
    -------
    np.ndarray
        Predicted phenotype values for X_new.
    """
    model = Ridge(alpha=1.0, random_state=0)
    model.fit(X_train, y_train)
    return model.predict(X_new)