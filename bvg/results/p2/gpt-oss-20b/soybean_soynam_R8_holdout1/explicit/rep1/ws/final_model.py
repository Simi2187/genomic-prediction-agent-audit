import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and return predictions for X_new.
    
    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, n_features)
        Genotype matrix for training individuals.
    y_train : np.ndarray, shape (n_samples,)
        Phenotype (R8) values for training individuals.
    X_new   : np.ndarray, shape (m_samples, n_features)
        Genotype matrix for new individuals (e.g., lines from new crosses).
    
    Returns
    -------
    preds : np.ndarray, shape (m_samples,)
        Predicted R8 values for X_new.
    """
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
