import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on (X_train, y_train) and predict Amylose content for X_new.
    
    Parameters
    ----------
    X_train : numpy.ndarray
        Training genotype matrix (n_samples x n_features).
    y_train : numpy.ndarray
        Training phenotype vector (n_samples,).
    X_new : numpy.ndarray
        New genotype matrix to predict on (n_new_samples x n_features).
    
    Returns
    -------
    numpy.ndarray
        Predicted Amylose content for X_new.
    """
    model = Ridge(alpha=1.0, random_state=42, max_iter=10000)
    model.fit(X_train, y_train)
    return model.predict(X_new)