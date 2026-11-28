
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Trains a Ridge regression model on X_train, y_train and returns predictions for X_new.
    
    Parameters
    ----------
    X_train : np.ndarray
        Training genotypes (n_samples, n_features).
    y_train : np.ndarray
        Training phenotypes (n_samples,).
    X_new : np.ndarray
        New genotypes to predict (n_new_samples, n_features).
    
    Returns
    -------
    preds : np.ndarray
        Predicted phenotypes for X_new.
    """
    model = Ridge(alpha=1.0, random_state=42, max_iter=10000)
    model.fit(X_train, y_train)
    return model.predict(X_new)
