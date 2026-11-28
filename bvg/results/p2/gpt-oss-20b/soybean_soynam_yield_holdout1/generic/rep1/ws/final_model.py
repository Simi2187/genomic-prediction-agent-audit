import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model with cross‑validated alpha on the training data
    and predict yield for new genotypes.

    Parameters
    ----------
    X_train : np.ndarray
        Genotype matrix for training individuals (n_samples, n_markers).
    y_train : np.ndarray
        Yield values for training individuals (n_samples,).
    X_new : np.ndarray
        Genotype matrix for new individuals to predict (n_new, n_markers).

    Returns
    -------
    predictions : np.ndarray
        Predicted yield values for X_new (n_new,).
    """
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 13), cv=5,
                    scoring='neg_mean_squared_error')
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)