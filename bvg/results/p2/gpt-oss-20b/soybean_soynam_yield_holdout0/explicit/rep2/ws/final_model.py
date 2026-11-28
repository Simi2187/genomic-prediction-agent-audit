
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on the provided training data
    and return predictions for X_new.
    
    Parameters
    ----------
    X_train : numpy.ndarray
        Genotype matrix (samples x markers).
    y_train : numpy.ndarray
        Phenotype vector (samples,).
    X_new   : numpy.ndarray
        Genotype matrix for new samples (samples x markers).
    
    Returns
    -------
    preds : numpy.ndarray
        Predicted yields for X_new.
    """
    alpha_grid = np.logspace(-2, 4, 10)
    ridge = RidgeCV(alphas=alpha_grid)
    ridge.fit(X_train, y_train)
    preds = ridge.predict(X_new)
    return preds
