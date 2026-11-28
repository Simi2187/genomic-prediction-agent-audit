
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train (genotypes) and y_train (height),
    and return predictions for X_new.

    Parameters
    ----------
    X_train : numpy.ndarray, shape (n_samples, n_features)
        Genotype matrix for training individuals.
    y_train : numpy.ndarray, shape (n_samples,)
        Phenotype values for training individuals.
    X_new   : numpy.ndarray, shape (n_new_samples, n_features)
        Genotype matrix for new individuals to predict.

    Returns
    -------
    predictions : numpy.ndarray, shape (n_new_samples,)
        Predicted height values for X_new.
    """
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_new)
    return predictions
