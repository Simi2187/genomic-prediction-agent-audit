
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.

    Parameters
    ----------
    X_train : numpy.ndarray
        Genotype matrix of shape (n_samples, n_features).
    y_train : numpy.ndarray
        Phenotype vector of shape (n_samples,).
    X_new : numpy.ndarray
        Genotype matrix for prediction of shape (m_samples, n_features).

    Returns
    -------
    preds : numpy.ndarray
        Predicted phenotype values for X_new.
    """
    alphas = np.logspace(-3, 3, 50)
    ridge = RidgeCV(alphas=alphas)
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
