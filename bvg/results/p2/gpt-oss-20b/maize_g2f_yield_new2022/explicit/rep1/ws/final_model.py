import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Fit a genomic prediction model on the training data and predict yields for new hybrids.

    Parameters
    ----------
    X_train : np.ndarray
        Genotype matrix for training individuals (n_samples x n_markers).
    y_train : np.ndarray
        Phenotype vector for training individuals (n_samples,).
    X_new : np.ndarray
        Genotype matrix for new individuals to predict (m_samples x n_markers).

    Returns
    -------
    predictions : np.ndarray
        Predicted yields for X_new (m_samples,).
    """
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 7))
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
