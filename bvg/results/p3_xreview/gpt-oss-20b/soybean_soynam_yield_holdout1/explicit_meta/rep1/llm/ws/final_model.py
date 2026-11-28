
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """
    Train a Ridge regression model on (X_train, y_train) and predict on X_new.
    This function is self-contained and does not load any external files.
    Parameters
    ----------
    X_train : np.ndarray
        Training genotype matrix (individuals x markers).
    y_train : np.ndarray
        Training phenotypes (yield).
    X_new : np.ndarray
        Genotype matrix for new individuals to predict.
    Returns
    -------
    preds : np.ndarray
        Predicted yield values for X_new.
    """
    ridge = RidgeCV(alphas=[0.01, 0.1, 1, 10, 100])
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
