
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model with cross-validated alpha on the training data
    and predict phenotypes for X_new.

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
    alphas = np.logspace(-3, 3, 7)
    model = RidgeCV(alphas=alphas)
    model.fit(X_train, y_train)
    return model.predict(X_new)
