
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a ridge regression model on X_train, y_train and predict on X_new.

    Parameters
    ----------
    X_train : np.ndarray, shape (n_train, n_features)
        Genotype matrix for training individuals.
    y_train : np.ndarray, shape (n_train,)
        Phenotype values for training individuals.
    X_new   : np.ndarray, shape (n_new, n_features)
        Genotype matrix for new individuals to predict.

    Returns
    -------
    preds : np.ndarray, shape (n_new,)
        Predicted R8 values for X_new.
    """
    model = Ridge(alpha=1.0, fit_intercept=True)
    model.fit(X_train, y_train)
    return model.predict(X_new)
