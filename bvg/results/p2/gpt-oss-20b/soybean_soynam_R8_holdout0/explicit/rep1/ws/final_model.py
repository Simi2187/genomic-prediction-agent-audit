import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and return predictions for X_new.
    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, n_features)
        Genotype matrix for training individuals.
    y_train : np.ndarray, shape (n_samples,)
        Phenotype vector (R8) for training individuals.
    X_new   : np.ndarray, shape (n_new_samples, n_features)
        Genotype matrix for new individuals to predict.
    Returns
    -------
    y_pred : np.ndarray, shape (n_new_samples,)
        Predicted R8 values for the new individuals.
    """
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 13))
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
