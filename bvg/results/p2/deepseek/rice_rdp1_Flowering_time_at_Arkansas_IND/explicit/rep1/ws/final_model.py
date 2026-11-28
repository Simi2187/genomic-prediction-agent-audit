
import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    # Remove NaNs in y
    ok = ~np.isnan(y_train)
    X_train = X_train[ok]
    y_train = y_train[ok]

    # Standardize markers
    mu = X_train.mean(0)
    sd = X_train.std(0)
    sd[sd == 0] = 1.0
    Ztr = (X_train - mu) / sd
    Zte = (X_new - mu) / sd

    # Genomic relationship matrix (GBLUP)
    p = Ztr.shape[1]
    G = Ztr @ Ztr.T / p
    yc = y_train - y_train.mean()

    # Ridge regularization (alpha=0.3 gave best cross-group generalization
    # in leave-one-subpopulation-out evaluation)
    alpha = 0.3
    A = G + alpha * np.eye(len(y_train))
    a = np.linalg.solve(A, yc)

    Gte = Zte @ Ztr.T / p
    pred = Gte @ a + y_train.mean()
    return np.asarray(pred).ravel()
