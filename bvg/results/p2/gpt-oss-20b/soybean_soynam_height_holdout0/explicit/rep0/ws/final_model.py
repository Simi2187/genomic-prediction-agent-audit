import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and return predictions for X_new.

    Parameters
    ----------
    X_train : numpy.ndarray, shape (n_samples, n_features)
        Training genotype matrix.
    y_train : numpy.ndarray, shape (n_samples,)
        Training phenotypes (height).
    X_new : numpy.ndarray, shape (m_samples, n_features)
        New genotype matrix to predict.

    Returns
    -------
    predictions : numpy.ndarray, shape (m_samples,)
        Predicted heights.
    """
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
