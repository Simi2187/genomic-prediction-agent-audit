
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """
    Train a Ridge regression model on X_train, y_train and return predictions for X_new.
    Regularization strength (alpha) is chosen by 5‑fold CV on the training data.
    """
    ridge = RidgeCV(alphas=np.logspace(-6, 6, 13), cv=5,
                    scoring='neg_mean_squared_error')
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
