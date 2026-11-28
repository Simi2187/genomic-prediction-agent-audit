
"""
final_model.py – Self-contained genomic prediction model for soybean yield.

Usage:
    from final_model import fit_predict
    preds = fit_predict(X_train, y_train, X_new)
"""

import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """
    Train a ridge regression model on the supplied training data and predict yields
    for new genotypes.

    Parameters
    ----------
    X_train : np.ndarray
        Genotype matrix for training individuals (n_samples, n_markers).
    y_train : np.ndarray
        Phenotype vector for training individuals (n_samples,).
    X_new : np.ndarray
        Genotype matrix for new individuals to predict (m_samples, n_markers).

    Returns
    -------
    np.ndarray
        Predicted yield values for X_new (m_samples,).
    """
    model = RidgeCV(alphas=np.logspace(-6, 6, 13))
    model.fit(X_train, y_train)
    return model.predict(X_new)
