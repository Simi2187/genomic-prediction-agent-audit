
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """
    Train a Ridge regression model on X_train, y_train and return predictions for X_new.
    """
    model = Ridge(alpha=1.0, random_state=42, solver='auto')
    model.fit(X_train, y_train)
    return model.predict(X_new)
