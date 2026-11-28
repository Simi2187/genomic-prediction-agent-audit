
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a ridge regression model on X_train, y_train and return predictions for X_new.
    Parameters
    ----------
    X_train : numpy.ndarray
        Genotype matrix for training (individuals x markers)
    y_train : numpy.ndarray
        Phenotype vector for training (individuals,)
    X_new : numpy.ndarray
        Genotype matrix for prediction (individuals x markers)
    Returns
    -------
    numpy.ndarray
        Predicted phenotypes for X_new
    """
    # Use the alpha that was optimal in the leave‑family‑out evaluation (~10.0).
    model = Ridge(alpha=10.0, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
