
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on (X_train, y_train) and return predictions for X_new.
    
    Parameters
    ----------
    X_train : numpy.ndarray
        Training genotype matrix (n_samples_train x n_features).
    y_train : numpy.ndarray
        Training phenotypes (n_samples_train,).
    X_new   : numpy.ndarray
        New genotype matrix for which predictions are required 
        (n_samples_new x n_features).
    
    Returns
    -------
    numpy.ndarray
        Predictions for X_new.
    """
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
