import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.
    
    Parameters
    ----------
    X_train : numpy.ndarray
        Training genotype matrix (n_samples, n_features).
    y_train : numpy.ndarray
        Training phenotypes (n_samples,).
    X_new   : numpy.ndarray
        New genotype matrix to predict (m_samples, n_features).
    
    Returns
    -------
    predictions : numpy.ndarray
        Predicted phenotypes for X_new.
    """
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_new_s = scaler.transform(X_new)

    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train_s, y_train)
    return model.predict(X_new_s)
