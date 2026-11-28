"""Self‑contained model for genomic prediction of maize hybrid yield.

Usage:
    from final_model import fit_predict
    preds = fit_predict(X_train, y_train, X_new)
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """Train a RandomForestRegressor on the provided training data and return predictions for X_new.

    Parameters
    ----------
    X_train : np.ndarray
        Genotype matrix for training individuals (n_samples, n_markers).
    y_train : np.ndarray
        Yield phenotypes for training individuals (n_samples,).
    X_new : np.ndarray
        Genotype matrix for new individuals to predict (n_new_samples, n_markers).

    Returns
    -------
    np.ndarray
        Predicted yield values for X_new.
    """
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model.predict(X_new)
