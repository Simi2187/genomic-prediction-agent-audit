
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.

    Parameters
    ----------
    X_train : numpy.ndarray
        Genotype matrix for training data.
    y_train : numpy.ndarray
        Seed length phenotypes for training data.
    X_new : numpy.ndarray
        Genotype matrix for new data to predict.

    Returns
    -------
    numpy.ndarray
        Predicted seed lengths for X_new.
    """
    model = Ridge(alpha=1.0, fit_intercept=True, random_state=0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
