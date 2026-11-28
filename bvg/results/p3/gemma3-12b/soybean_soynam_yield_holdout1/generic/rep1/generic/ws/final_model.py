
import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train_mean = np.mean(X_train, axis=0)
    X_train_centered = X_train - X_train_mean
    y_train_mean = np.mean(y_train)
    y_train_centered = y_train - y_train_mean

    beta = np.linalg.solve(X_train_centered.T @ X_train_centered, X_train_centered.T @ y_train_centered)
    y_pred = X_new @ beta + y_train_mean
    return y_pred
