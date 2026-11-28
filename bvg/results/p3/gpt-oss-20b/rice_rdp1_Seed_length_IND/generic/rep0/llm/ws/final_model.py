
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """
    Train a ridge regression model on the supplied training data and predict
    seed length for new genotypes.

    Parameters
    ----------
    X_train : np.ndarray
        Genotype matrix of shape (n_samples, n_markers).
    y_train : np.ndarray
        Phenotype vector of shape (n_samples,).
    X_new : np.ndarray
        Genotype matrix for which predictions are required.

    Returns
    -------
    np.ndarray
        Predicted seed length values for X_new.
    """
    model = RidgeCV(alphas=np.logspace(-3, 3, 13), cv=5)
    model.fit(X_train, y_train)
    return model.predict(X_new)
