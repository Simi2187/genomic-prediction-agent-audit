import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.

    Parameters
    ----------
    X_train : np.ndarray
        Training genotype matrix (n_samples_train, n_markers).
    y_train : np.ndarray
        Training phenotype vector (n_samples_train,).
    X_new : np.ndarray
        New genotype matrix to predict (n_samples_new, n_markers).

    Returns
    -------
    predictions : np.ndarray
        Predicted flowering time values (n_samples_new,).
    """
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
