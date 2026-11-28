import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.

    Parameters
    ----------
    X_train : numpy.ndarray
        Training genotype matrix.
    y_train : numpy.ndarray
        Training phenotypes.
    X_new : numpy.ndarray
        New genotype matrix to predict.

    Returns
    -------
    numpy.ndarray
        Predicted phenotypes for X_new.
    """
    alphas = np.logspace(-3, 3, 7)
    model = RidgeCV(alphas=alphas)
    model.fit(X_train, y_train)
    return model.predict(X_new)