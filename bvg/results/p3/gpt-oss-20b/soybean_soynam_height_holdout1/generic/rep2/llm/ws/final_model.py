
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and return predictions for X_new.
    
    Parameters
    ----------
    X_train : np.ndarray
        Genotype matrix of training individuals (n_samples, n_features).
    y_train : np.ndarray
        Phenotype vector of training individuals (n_samples,).
    X_new : np.ndarray
        Genotype matrix of new individuals to predict (n_new, n_features).
    
    Returns
    -------
    preds : np.ndarray
        Predicted height values for X_new.
    """
    model = RidgeCV(alphas=np.logspace(-3, 3, 10), cv=5, scoring='neg_mean_squared_error')
    model.fit(X_train, y_train)
    return model.predict(X_new)
