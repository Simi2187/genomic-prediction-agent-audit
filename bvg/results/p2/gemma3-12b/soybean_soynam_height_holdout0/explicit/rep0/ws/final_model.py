
import numpy as np
from sklearn.linear_model import Ridge
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    """
    Predicts height for new samples using a Ridge regression model.

    Args:
        X_train (np.ndarray): Genotype data for training samples.
        y_train (np.ndarray): Height values for training samples.
        X_new (np.ndarray): Genotype data for new samples.

    Returns:
        np.ndarray: Predicted height values for new samples.
    """
    model = Ridge(alpha=0.01)
    model.fit(X_train, y_train)
    return model.predict(X_new)
