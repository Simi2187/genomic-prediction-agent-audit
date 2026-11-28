
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """
    Train a Ridge regression model on X_train, y_train and return predictions for X_new.
    Parameters
    ----------
    X_train : np.ndarray
        Genotype matrix (individuals ¡Á markers) for training.
    y_train : np.ndarray
        Phenotype vector (plant height) for training.
    X_new : np.ndarray
        Genotype matrix for which predictions are required.

    Returns
    -------
    np.ndarray
        Predicted plant height for each row in X_new.
    """
    # Use a standard scaler followed by ridge regression
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=1.0, random_state=0))
    ])
    model.fit(X_train, y_train)
    return model.predict(X_new)
