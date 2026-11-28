
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.
    Parameters
    ----------
    X_train : numpy.ndarray, shape (n_samples, n_features)
        Genotype matrix for training.
    y_train : numpy.ndarray, shape (n_samples,)
        Yield values for training.
    X_new : numpy.ndarray, shape (m_samples, n_features)
        Genotype matrix for new individuals to predict.

    Returns
    -------
    predictions : numpy.ndarray, shape (m_samples,)
        Predicted yield values for X_new.
    """
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
