
import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    mu_marker = X_train.mean(axis=0)
    Xtr = X_train - mu_marker
    Xte = X_new - mu_marker

    mu_y = y_train.mean()
    yc = y_train - mu_y

    K = Xtr @ Xtr.T
    Kte = Xte @ Xtr.T

    lam = 700.0
    n = K.shape[0]
    A = K + lam * np.eye(n)
    alpha = np.linalg.solve(A, yc)

    preds = Kte @ alpha + mu_y
    return preds
