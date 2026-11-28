
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train and y_train, and return predictions for X_new.
    Parameters
    ----------
    X_train : numpy.ndarray, shape (n_samples, n_features)
    y_train : numpy.ndarray, shape (n_samples,)
    X_new   : numpy.ndarray, shape (n_new_samples, n_features)
    Returns
    -------
    y_pred : numpy.ndarray, shape (n_new_samples,)
    """
    model = RidgeCV(alphas=np.logspace(-3, 3, 7), cv=5,
                    scoring="neg_mean_squared_error")
    model.fit(X_train, y_train)
    return model.predict(X_new)
