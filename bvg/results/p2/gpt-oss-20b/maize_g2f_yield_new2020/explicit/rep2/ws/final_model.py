
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a ridge regression model on X_train, y_train and predict on X_new.

    Parameters
    ----------
    X_train : numpy.ndarray, shape (n_samples, n_features)
        Genotype matrix of training individuals.
    y_train : numpy.ndarray, shape (n_samples,)
        Yield values of training individuals.
    X_new   : numpy.ndarray, shape (n_new, n_features)
        Genotype matrix of new individuals to predict.

    Returns
    -------
    y_pred : numpy.ndarray, shape (n_new,)
        Predicted yields for the new individuals.
    """
    alphas = np.logspace(-2, 2, 10)
    model = RidgeCV(alphas=alphas, cv=5, scoring='neg_mean_squared_error')
    model.fit(X_train, y_train)
    return model.predict(X_new)
