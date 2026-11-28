import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """Train a Ridge regression model and predict on new data."""
    model = Ridge(alpha=1.0, random_state=0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
