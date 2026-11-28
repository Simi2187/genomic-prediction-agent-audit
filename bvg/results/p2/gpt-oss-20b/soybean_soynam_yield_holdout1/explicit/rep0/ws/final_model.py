
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """
    Train a Ridge regression model on the training data and predict on new genotypes.

    Parameters
    ----------
    X_train : np.ndarray
        Genotype matrix for training individuals (n_samples x n_features).
    y_train : np.ndarray
        Phenotype vector for training individuals.
    X_new : np.ndarray
        Genotype matrix for new individuals to predict (n_new x n_features).

    Returns
    -------
    np.ndarray
        Predicted phenotype values for X_new.
    """
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
