
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model with cross‑validated alpha on the provided training data
    and return predictions for X_new.

    Parameters
    ----------
    X_train : np.ndarray
        Genotype matrix of shape (n_samples, n_features).
    y_train : np.ndarray
        Phenotype vector of shape (n_samples,).
    X_new : np.ndarray
        Genotype matrix for new samples.

    Returns
    -------
    np.ndarray
        Predicted phenotype values for X_new.
    """
    model = RidgeCV(alphas=np.logspace(-3, 3, 13), cv=5)
    model.fit(X_train, y_train)
    return model.predict(X_new)
