
import numpy as np

def fit_predict(X_train, y_train, X_new, ridge_lambda=0.1):
    n_train = len(y_train)
    n_new = len(X_new)

    # Add ridge penalty
    identity_matrix = np.eye(X_train.shape[1])
    X_train_mean = np.mean(X_train, axis=0)
    X_train_centered = X_train - X_train_mean
    X_new_mean = np.mean(X_train, axis=0)  # Use training data mean for new data
    X_new_centered = X_new - X_new_mean

    beta = np.linalg.solve(X_train_centered.T @ X_train_centered + ridge_lambda * identity_matrix,
                           X_train_centered.T @ y_train)
    y_pred = X_new_centered @ beta
    return y_pred
