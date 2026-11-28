import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """
    Train a Ridge regression model on the full training set and predict
    flowering time for new genotypes.

    Parameters
    ----------
    X_train : np.ndarray
        Genotype matrix for training individuals (samples x markers).
    y_train : np.ndarray
        Flowering time observations for training individuals.
    X_new : np.ndarray
        Genotype matrix for individuals to predict.

    Returns
    -------
    preds : np.ndarray
        Predicted flowering time for X_new.
    """
    # Use a default Ridge model with alpha=1.0 (can be tuned if desired)
    model = Ridge(alpha=1.0, random_state=42, solver='auto')
    model.fit(X_train, y_train)
    preds = model.predict(X_new)
    return preds
