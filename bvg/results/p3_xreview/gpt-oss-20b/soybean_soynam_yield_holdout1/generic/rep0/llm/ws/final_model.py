
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a ridge regression model on all provided training data and
    return predictions for new genotypes.

    Parameters
    ----------
    X_train : numpy.ndarray
        Genotype matrix for training samples (n_samples x n_markers).
    y_train : numpy.ndarray
        Yield values for training samples (n_samples,).
    X_new   : numpy.ndarray
        Genotype matrix for new samples to predict.

    Returns
    -------
    predictions : numpy.ndarray
        Predicted yield for each new sample.
    """
    alphas = np.logspace(-6, 6, 13)
    ridge = RidgeCV(alphas=alphas)
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
