import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.
    
    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, n_features)
        Genotype matrix of training individuals.
    y_train : np.ndarray, shape (n_samples,)
        Amylose content of training individuals.
    X_new : np.ndarray, shape (n_new, n_features)
        Genotype matrix of individuals to predict.
    
    Returns
    -------
    predictions : np.ndarray, shape (n_new,)
        Predicted amylose content for X_new.
    """
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)