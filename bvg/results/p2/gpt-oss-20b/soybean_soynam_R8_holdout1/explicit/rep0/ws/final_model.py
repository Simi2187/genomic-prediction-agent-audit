import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on the provided training data
    and return predictions for X_new.

    Parameters
    ----------
    X_train : numpy.ndarray, shape (n_samples, n_features)
        Genotype matrix of training individuals.
    y_train : numpy.ndarray, shape (n_samples,)
        Phenotype values (R8) for training individuals.
    X_new   : numpy.ndarray, shape (n_new_samples, n_features)
        Genotype matrix of new individuals to predict.

    Returns
    -------
    preds : numpy.ndarray, shape (n_new_samples,)
        Predicted R8 values for X_new.
    """
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
