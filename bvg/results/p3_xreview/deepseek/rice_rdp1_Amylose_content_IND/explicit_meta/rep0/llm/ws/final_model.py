
import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # standardize SNP markers using training statistics
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    A = (X_train - mu) / sd
    B = (X_new - mu) / sd

    p = A.shape[1]
    # linear genomic relationship matrix (GBLUP / kernel ridge)
    K = A @ A.T / p
    K_new = B @ A.T / p

    n = len(y_train)
    alpha = 3.0
    ymean = y_train.mean()
    sol = np.linalg.solve(K + alpha * np.eye(n), y_train - ymean)
    return K_new @ sol + ymean
