
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and return predictions for X_new.
    
    Parameters
    ----------
    X_train : numpy.ndarray, shape (n_samples, n_features)
        Training genotypes.
    y_train : numpy.ndarray, shape (n_samples,)
        Training phenotypes (Amylose content).
    X_new : numpy.ndarray, shape (m_samples, n_features)
        New genotypes to predict.
        
    Returns
    -------
    predictions : numpy.ndarray, shape (m_samples,)
        Predicted Amylose content.
    """
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
