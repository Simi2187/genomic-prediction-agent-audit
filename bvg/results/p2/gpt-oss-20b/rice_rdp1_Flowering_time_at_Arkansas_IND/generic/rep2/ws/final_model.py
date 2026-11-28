
import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    """
    Train a Random Forest regressor on X_train, y_train and return predictions for X_new.
    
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
    model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1)
    model.fit(X_train, y_train)
    return model.predict(X_new)
