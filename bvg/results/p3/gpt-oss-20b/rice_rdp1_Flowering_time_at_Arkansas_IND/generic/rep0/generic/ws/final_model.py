
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.
    
    Parameters
    ----------
    X_train : numpy.ndarray
        Training genotypes (n_samples, n_markers).
    y_train : numpy.ndarray
        Training phenotypes (n_samples,).
    X_new : numpy.ndarray
        New genotypes to predict (n_new_samples, n_markers).
    
    Returns
    -------
    preds : numpy.ndarray
        Predicted flowering times for X_new.
    """
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_new_std = scaler.transform(X_new)
    model = Ridge(alpha=1.0, random_state=0)
    model.fit(X_train_std, y_train)
    preds = model.predict(X_new_std)
    return preds
