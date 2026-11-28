
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on (X_train, y_train) and return predictions for X_new.
    Parameters:
        X_train (np.ndarray): Training genotypes, shape (n_samples, n_features).
        y_train (np.ndarray): Training phenotypes, shape (n_samples,).
        X_new   (np.ndarray): New genotypes, shape (n_new, n_features).
    Returns:
        np.ndarray: Predicted R8 values for X_new.
    """
    model = Ridge(alpha=1.0, fit_intercept=True, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
