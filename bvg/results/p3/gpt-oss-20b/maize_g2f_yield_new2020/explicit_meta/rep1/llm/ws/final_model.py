
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a ridge regression model on (X_train, y_train) and return predictions for X_new.
    
    Parameters
    ----------
    X_train : np.ndarray
        Genotype matrix for training samples (n_samples, n_markers).
    y_train : np.ndarray
        Target yields for training samples (n_samples,).
    X_new : np.ndarray
        Genotype matrix for new samples to predict (n_new_samples, n_markers).
    
    Returns
    -------
    predictions : np.ndarray
        Predicted yields for X_new (n_new_samples,).
    """
    alphas = np.logspace(-3, 3, 13)
    model = RidgeCV(alphas=alphas, cv=5, scoring='neg_mean_squared_error')
    model.fit(X_train, y_train)
    return model.predict(X_new)
