
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.

    Parameters
    ----------
    X_train : numpy.ndarray
        Genotype matrix for training (n_samples, n_markers).
    y_train : numpy.ndarray
        Phenotype vector for training (n_samples,).
    X_new : numpy.ndarray
        Genotype matrix for prediction (m_samples, n_markers).

    Returns
    -------
    predictions : numpy.ndarray
        Predicted phenotype values for X_new.
    """
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 10), cv=5,
                    scoring="neg_mean_squared_error")
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
