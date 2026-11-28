
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and return predictions for X_new.

    Parameters
    ----------
    X_train : numpy.ndarray
        Training genotypes (n_samples ¡Á n_markers).
    y_train : numpy.ndarray
        Training phenotypes (n_samples,).
    X_new : numpy.ndarray
        New genotypes to predict (n_new_samples ¡Á n_markers).

    Returns
    -------
    predictions : numpy.ndarray
        Predicted seed length for each sample in X_new.
    """
    model = Ridge(alpha=1.0, random_state=42, max_iter=10000)
    model.fit(X_train, y_train)
    return model.predict(X_new)
