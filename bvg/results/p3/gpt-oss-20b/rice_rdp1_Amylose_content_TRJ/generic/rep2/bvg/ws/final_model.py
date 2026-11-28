
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.
    
    Parameters
    ----------
    X_train : numpy.ndarray, shape (n_samples, n_features)
        Genotype matrix for training.
    y_train : numpy.ndarray, shape (n_samples,)
        Phenotype vector for training.
    X_new   : numpy.ndarray, shape (m_samples, n_features)
        Genotype matrix for prediction.
    
    Returns
    -------
    predictions : numpy.ndarray, shape (m_samples,)
        Predicted Amylose content for X_new.
    """
    # Standardise features based on training data
    mean = X_train.mean(axis=0)
    std  = X_train.std(axis=0, ddof=0)
    # Avoid division by zero
    std[std == 0] = 1.0
    
    X_train_std = (X_train - mean) / std
    X_new_std   = (X_new   - mean) / std
    
    # Fit Ridge (alpha=1.0, default settings)
    model = Ridge(alpha=1.0, random_state=42, solver='auto', max_iter=10000)
    model.fit(X_train_std, y_train)
    
    return model.predict(X_new_std)
