
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """
    GBLUP genomic prediction model.
    Fits a linear (GBLUP) kernel ridge regression:
        y = 1*mu + K alpha,  K = (X - mean)(X - mean)^T
    solved via (K + lam*I) alpha = (y - mu).
    Regularization lam selected by leave-one-family-out cross-validation
    (optimum ~700 on standardized scale for this dataset).
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Center markers using training means
    mu_marker = X_train.mean(axis=0)
    Xtr = X_train - mu_marker
    Xte = X_new - mu_marker

    # Center phenotype
    mu_y = y_train.mean()
    yc = y_train - mu_y

    # Linear (GBLUP) kernel
    K = Xtr @ Xtr.T
    Kte = Xte @ Xtr.T

    lam = 700.0
    n = K.shape[0]
    A = K + lam * np.eye(n)
    alpha = np.linalg.solve(A, yc)

    preds = Kte @ alpha + mu_y
    return preds
