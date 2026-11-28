import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and return predictions for X_new.

    Parameters
    ----------
    X_train : numpy.ndarray
        Training genotype matrix (n_samples, n_features).
    y_train : numpy.ndarray
        Training phenotype vector (n_samples,).
    X_new : numpy.ndarray
        New genotype matrix to predict (n_new_samples, n_features).

    Returns
    -------
    numpy.ndarray
        Predicted phenotype values for X_new.
    """
    model = Ridge(alpha=1.0, random_state=0)
    model.fit(X_train, y_train)
    return model.predict(X_new)