import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a genomic prediction model on the provided training data and
    return predictions for X_new.

    Parameters
    ----------
    X_train : numpy.ndarray
        Training genotype matrix (n_samples ¡Á n_markers).
    y_train : numpy.ndarray
        Training phenotype vector (n_samples,).
    X_new : numpy.ndarray
        Genotype matrix for new individuals (n_new ¡Á n_markers).

    Returns
    -------
    predictions : numpy.ndarray
        Predicted phenotypes for X_new.
    """
    # Use RidgeCV to select regularization strength automatically
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 10), cv=5, n_jobs=-1)
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)