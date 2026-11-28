import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on the provided training data and predict
    phenotypes for new genotypes.

    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, n_features)
        Genotype matrix for training individuals.
    y_train : np.ndarray, shape (n_samples,)
        Observed height values for training individuals.
    X_new   : np.ndarray, shape (n_new, n_features)
        Genotype matrix for individuals to predict.

    Returns
    -------
    preds : np.ndarray, shape (n_new,)
        Predicted height values for the new individuals.
    """
    alphas = np.logspace(-3, 3, 10)
    model = RidgeCV(alphas=alphas)
    model.fit(X_train, y_train)
    return model.predict(X_new)