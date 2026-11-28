import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on the provided training data
    and return predictions for X_new.
    
    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, n_features)
        Genotype matrix for training samples.
    y_train : np.ndarray, shape (n_samples,)
        Phenotype values for training samples.
    X_new   : np.ndarray, shape (m_samples, n_features)
        Genotype matrix for new samples to predict.
    
    Returns
    -------
    preds : np.ndarray, shape (m_samples,)
        Predicted yield values for X_new.
    """
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 7))
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)