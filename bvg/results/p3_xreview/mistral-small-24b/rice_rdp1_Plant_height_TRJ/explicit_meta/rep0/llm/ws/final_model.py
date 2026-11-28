
import numpy as np

def compute_kinship_matrix(X):
    n = X.shape[0]
    return (X @ X.T) / (n-1)  # Uncentered kinship matrix

def gblup_predict(X_train, y_train, X_new):
    n = X_train.shape[0]
    G = compute_kinship_matrix(X_train)

    # Add small value to diagonal for numerical stability
    G += np.eye(n) * 1e-6

    # Solve for u (breeding values)
    u = np.linalg.solve(G + np.eye(n), y_train - np.mean(y_train))

    # Compute predictions for new data
    G_new = (X_new @ X_train.T) / (n-1)
    predictions = np.mean(y_train) + G_new @ u

    return predictions

def fit_predict(X_train, y_train, X_new):
    # Remove columns with zero variance
    zero_var_cols = np.where(np.std(X_train, axis=0) == 0)[0]
    X_train = np.delete(X_train, zero_var_cols, axis=1)
    X_new = np.delete(X_new, zero_var_cols, axis=1)

    # Center the genotypes (mean=0)
    X_train_centered = X_train - np.mean(X_train, axis=0)
    X_new_centered = X_new - np.mean(X_train, axis=0)  # Use training mean

    # Use GBLUP for prediction
    predictions = gblup_predict(X_train_centered, y_train, X_new_centered)
    return predictions
