import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model with cross‑validated regularisation on X_train, y_train
    and return predictions for X_new.

    Parameters
    ----------
    X_train : numpy.ndarray
        Training genotypes (n_samples × n_features).
    y_train : numpy.ndarray
        Training phenotypes (n_samples,).
    X_new : numpy.ndarray
        New genotypes to predict (m_samples × n_features).

    Returns
    -------
    predictions : numpy.ndarray
        Predicted phenotypes for X_new.
    """
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 7), scoring='neg_mean_squared_error', cv=3)
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)