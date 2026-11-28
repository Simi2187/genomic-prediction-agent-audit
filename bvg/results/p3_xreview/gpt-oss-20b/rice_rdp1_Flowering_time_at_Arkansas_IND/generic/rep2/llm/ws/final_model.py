
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    """
    Train a standardized Ridge regression model on X_train, y_train and predict X_new.
    
    Parameters
    ----------
    X_train : numpy.ndarray
        Genotype matrix for training (samples x markers).
    y_train : numpy.ndarray
        Phenotype vector for training.
    X_new   : numpy.ndarray
        Genotype matrix for new individuals.
    
    Returns
    -------
    preds : numpy.ndarray
        Predicted flowering times for X_new.
    """
    model = make_pipeline(StandardScaler(with_mean=True, with_std=True),
                          Ridge(alpha=1.0, random_state=0))
    model.fit(X_train, y_train)
    return model.predict(X_new)
