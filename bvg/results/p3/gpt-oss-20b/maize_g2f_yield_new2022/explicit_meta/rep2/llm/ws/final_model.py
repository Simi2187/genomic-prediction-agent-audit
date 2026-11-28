"""Self‑contained genomic prediction model using Ridge regression.

Usage:
    from final_model import fit_predict
    preds = fit_predict(X_train, y_train, X_new)
"""

import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """Train a Ridge regression model and predict yields for new hybrids.

    Parameters
    ----------
    X_train : np.ndarray
        Genotype matrix for training hybrids (n_samples, n_markers).
    y_train : np.ndarray
        Yield phenotypes for training hybrids (n_samples,).
    X_new : np.ndarray
        Genotype matrix for new hybrids to predict (n_new_samples, n_markers).

    Returns
    -------
    np.ndarray
        Predicted yield values for X_new.
    ""
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
