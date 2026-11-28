
"""
A minimal genomic prediction module.
Usage:
    from final_model import fit_predict
    preds = fit_predict(X_train, y_train, X_new)
"""
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """
    Train a Ridge regression model on the provided training data
    and predict phenotypes for the new genotypes.

    Parameters
    ----------
    X_train : np.ndarray
        Training genotypes (n_samples x n_features).
    y_train : np.ndarray
        Training phenotypes (n_samples,).
    X_new : np.ndarray
        New genotypes to predict (m_samples x n_features).

    Returns
    -------
    np.ndarray
        Predicted phenotypes for X_new (m_samples,).
    """
    # Use a small set of alphas; RidgeCV will pick the best one.
    alphas = np.logspace(-3, 3, 7)
    model = RidgeCV(alphas=alphas, cv=None)
    model.fit(X_train, y_train)
    return model.predict(X_new)
