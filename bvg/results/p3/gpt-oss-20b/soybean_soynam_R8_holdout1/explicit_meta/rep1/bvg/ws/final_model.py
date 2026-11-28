import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.
    Parameters
    ----------
    X_train : numpy.ndarray
        Genotype matrix for training (samples x markers).
    y_train : numpy.ndarray
        Phenotype vector for training.
    X_new : numpy.ndarray
        Genotype matrix for new samples to predict.
    Returns
    -------
    y_pred : numpy.ndarray
        Predicted phenotype values for X_new.
    """
    model = Ridge(alpha=1.0, random_state=42, solver='auto')
    model.fit(X_train, y_train)
    return model.predict(X_new)