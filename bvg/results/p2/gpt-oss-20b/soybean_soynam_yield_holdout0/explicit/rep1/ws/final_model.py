
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.
    Each call trains a fresh model on the provided training data.
    """
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_new_std = scaler.transform(X_new)

    alphas = np.logspace(-3, 3, 7)
    ridge = RidgeCV(alphas=alphas)
    ridge.fit(X_train_std, y_train)

    return ridge.predict(X_new_std)
