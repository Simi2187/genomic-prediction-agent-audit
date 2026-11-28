
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and return predictions for X_new.
    
    Parameters
    ----------
    X_train : numpy.ndarray
        Genotype matrix for training samples (n_samples x n_markers).
    y_train : numpy.ndarray
        Phenotype vector for training samples (n_samples,).
    X_new : numpy.ndarray
        Genotype matrix for new samples to predict (n_new_samples x n_markers).
    
    Returns
    -------
    numpy.ndarray
        Predicted flowering time for X_new.
    """
    model = Ridge(alpha=1.0, random_state=0, max_iter=10000)
    model.fit(X_train, y_train)
    return model.predict(X_new)
