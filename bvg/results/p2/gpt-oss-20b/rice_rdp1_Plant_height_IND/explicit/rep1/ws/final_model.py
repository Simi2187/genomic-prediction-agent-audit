
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Trains a Ridge regression model on X_train, y_train and returns predictions for X_new.
    
    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, n_features)
        Training genotypes.
    y_train : np.ndarray, shape (n_samples,)
        Training phenotypes (Plant height).
    X_new   : np.ndarray, shape (m_samples, n_features)
        Genotypes for which predictions are required.
    
    Returns
    -------
    y_pred : np.ndarray, shape (m_samples,)
        Predicted Plant height values.
    """
    model = RidgeCV(cv=len(X_train))
    model.fit(X_train, y_train)
    return model.predict(X_new)
