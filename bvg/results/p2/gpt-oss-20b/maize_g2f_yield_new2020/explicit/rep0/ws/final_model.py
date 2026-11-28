
import numpy as np
from scipy.linalg import cholesky, solve_triangular

def fit_predict(X_train, y_train, X_new):
    # Remove markers with zero variance
    var_mask = X_train.std(axis=0, ddof=1) > 0
    X_train = X_train[:, var_mask]
    X_new = X_new[:, var_mask]

    # Center and scale
    X_centered = X_train - X_train.mean(axis=0)
    X_std = X_centered / X_train.std(axis=0, ddof=1)
    X_std = np.nan_to_num(X_std)

    # GRM
    K_train = (X_std @ X_std.T) / X_std.shape[1]
    lambda_reg = 0.1

    A = K_train + lambda_reg * np.eye(K_train.shape[0])
    L = cholesky(A, lower=True)
    beta = solve_triangular(L, y_train, lower=True)
    beta = solve_triangular(L.T, beta, lower=False)

    # New data
    X_centered_new = X_new - X_train.mean(axis=0)
    X_std_new = X_centered_new / X_train.std(axis=0, ddof=1)
    X_std_new = np.nan_to_num(X_std_new)

    K_test = (X_std_new @ X_std.T) / X_std.shape[1]
    y_pred = K_test @ beta
    return y_pred
