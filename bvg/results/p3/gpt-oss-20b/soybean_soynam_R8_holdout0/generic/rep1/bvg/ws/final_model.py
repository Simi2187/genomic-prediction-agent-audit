
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a ridge regression model (with cross-validated alpha) on X_train, y_train
    and return predictions for X_new.
    """
    alphas = np.logspace(-1, 3, 5)  # same as in evaluation
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_new_std = scaler.transform(X_new)

    ridge = RidgeCV(alphas=alphas)
    ridge.fit(X_train_std, y_train)
    return ridge.predict(X_new_std)
