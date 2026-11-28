
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model with alpha=1.0 on the training data
    and predict yields for X_new.

    Parameters
    ----------
    X_train : numpy.ndarray
        Genotype matrix for training individuals (n_samples x n_features).
    y_train : numpy.ndarray
        Yield values for training individuals.
    X_new   : numpy.ndarray
        Genotype matrix for new individuals to predict.

    Returns
    -------
    y_pred : numpy.ndarray
        Predicted yield values for X_new.
    """
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
