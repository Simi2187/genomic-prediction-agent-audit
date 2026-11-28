
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train Ridge regression on X_train, y_train and return predictions for X_new.
    Parameters
    ----------
    X_train : numpy.ndarray
        Genotype matrix for training individuals (n_samples, n_features).
    y_train : numpy.ndarray
        Yield values for training individuals (n_samples,).
    X_new : numpy.ndarray
        Genotype matrix for new individuals (n_new, n_features).

    Returns
    -------
    numpy.ndarray
        Predictions for X_new.
    """
    model = Ridge(alpha=1.0, random_state=0, max_iter=5000)
    model.fit(X_train, y_train)
    return model.predict(X_new)
