import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """Train a ridge regression model on X_train, y_train and return predictions for X_new.

    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, n_features)
        Genotype matrix for training individuals.
    y_train : np.ndarray, shape (n_samples,)
        Amylose content for training individuals.
    X_new : np.ndarray, shape (n_new_samples, n_features)
        Genotype matrix for new individuals to predict.

    Returns
    -------
    predictions : np.ndarray, shape (n_new_samples,)
        Predicted Amylose content for new individuals.
    """
    # Use a ridge regression with default hyper-parameters (alpha=1.0)
    model = Ridge(alpha=1.0, random_state=42, max_iter=10000)
    model.fit(X_train, y_train)
    return model.predict(X_new)
