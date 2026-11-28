
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.

    Parameters
    ----------
    X_train : np.ndarray
        Genotype matrix for training individuals (n_samples_train x n_markers).
    y_train : np.ndarray
        Phenotype vector for training individuals (n_samples_train,).
    X_new : np.ndarray
        Genotype matrix for new individuals (n_samples_new x n_markers).

    Returns
    -------
    predictions : np.ndarray
        Predicted flowering time for X_new (n_samples_new,).
    """
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
