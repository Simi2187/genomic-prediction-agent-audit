
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on (X_train, y_train) and return predictions for X_new.
    
    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples_train, n_features)
    y_train : np.ndarray, shape (n_samples_train,)
    X_new   : np.ndarray, shape (n_samples_new, n_features)
    
    Returns
    -------
    predictions : np.ndarray, shape (n_samples_new,)
    """
    ridge = RidgeCV(alphas=[0.1, 1, 10, 100, 1000], cv=5,
                    scoring='neg_mean_squared_error', fit_intercept=True)
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
