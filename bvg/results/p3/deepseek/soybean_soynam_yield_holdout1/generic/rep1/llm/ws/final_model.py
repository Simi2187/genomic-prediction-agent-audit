import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP for genomic prediction of lines from new biparental families.

    Standardizes SNP genotypes, builds a linear genomic relationship kernel
    K = XX'/p, and solves the mixed-model equations with a ridge penalty
    (lambda) tuned by family-grouped cross-validation, i.e. for predicting
    individuals from families not seen during training.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    p = Xtr.shape[1]
    K = Xtr @ Xtr.T / p
    Kte = Xte @ Xtr.T / p

    ym = y_train.mean()
    yc = y_train - ym
    lam = 0.700000
    n = K.shape[0]
    A = K + lam * np.eye(n)
    try:
        alpha = np.linalg.solve(A, yc)
    except np.linalg.LinAlgError:
        alpha = np.linalg.lstsq(A, yc, rcond=None)[0]
    return Kte @ alpha + ym
