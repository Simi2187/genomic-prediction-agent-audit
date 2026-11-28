import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and return predictions for X_new.
    Parameters
    ----------
    X_train : numpy.ndarray
        Genotype matrix of training individuals (n_samples x n_features).
    y_train : numpy.ndarray
        Phenotype vector of training individuals (n_samples,).
    X_new   : numpy.ndarray
        Genotype matrix of new individuals to predict (n_new_samples x n_features).
    Returns
    -------
    preds : numpy.ndarray
        Predicted phenotypes for X_new (n_new_samples,).
    """
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
