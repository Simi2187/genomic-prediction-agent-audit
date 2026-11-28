import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a ridge regression model on X_train, y_train and return predictions for X_new.
    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, n_features)
        Genotype matrix for training individuals.
    y_train : np.ndarray, shape (n_samples,)
        Phenotype vector (height) for training individuals.
    X_new : np.ndarray, shape (n_new_samples, n_features)
        Genotype matrix for new individuals to predict.
    Returns
    -------
    y_pred : np.ndarray, shape (n_new_samples,)
        Predicted height values for the new individuals.
    """
    model = Ridge(alpha=1.0, random_state=42, max_iter=10000)
    model.fit(X_train, y_train)
    return model.predict(X_new)