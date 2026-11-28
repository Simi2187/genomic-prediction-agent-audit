import numpy as np
from sklearn.linear_model import Ridge

# Best regularisation strength determined from cross‑validation on the full data
BEST_ALPHA = 754.3120063354608

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """
    Train a Ridge regression model on the provided training data and return predictions for X_new.

    Parameters
    ----------
    X_train : np.ndarray
        Genotype matrix for training samples (n_samples × n_features).
    y_train : np.ndarray
        Seed length values for training samples (n_samples,).
    X_new : np.ndarray
        Genotype matrix for new samples to predict (n_new_samples × n_features).

    Returns
    -------
    np.ndarray
        Predicted seed length values for the new samples.
    """
    model = Ridge(alpha=BEST_ALPHA, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
