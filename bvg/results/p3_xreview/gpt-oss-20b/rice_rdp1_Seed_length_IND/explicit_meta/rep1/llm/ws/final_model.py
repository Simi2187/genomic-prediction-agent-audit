import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """
    Train a RandomForestRegressor on X_train, y_train and return predictions for X_new.
    
    Parameters
    ----------
    X_train : np.ndarray
        Genotype matrix for training (n_samples, n_features).
    y_train : np.ndarray
        Seed length values for training (n_samples,).
    X_new : np.ndarray
        Genotype matrix for prediction (m_samples, n_features).
    
    Returns
    -------
    np.ndarray
        Predicted seed length values for X_new.
    """
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model.predict(X_new)