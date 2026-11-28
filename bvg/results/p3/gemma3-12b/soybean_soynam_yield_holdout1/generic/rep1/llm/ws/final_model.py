
import numpy as np

def fit_predict(X_train, y_train, X_new):
    # Center and scale the data
    X_train_mean = np.mean(X_train, axis=0)
    X_train_scaled = X_train - X_train_mean
    X_new_mean = np.mean(X_new, axis=0)
    X_new_scaled = X_new - X_new_mean

    l2_reg = 1e-4
    X_train_scaled = np.concatenate((np.ones((X_train_scaled.shape[0], 1)), X_train_scaled), axis=1)
    X_new_scaled = np.concatenate((np.ones((X_new_scaled.shape[0], 1)), X_new_scaled), axis=1)
    
    beta = np.linalg.solve(X_train_scaled.T @ X_train_scaled + l2_reg * np.eye(X_train_scaled.shape[1]), X_train_scaled.T @ y_train)
    y_pred = X_new_scaled @ beta
    return y_pred
