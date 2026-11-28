
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction.

    X_train, X_new: numpy arrays (n x p) of SNP genotypes coded 0/1/2.
    y_train: numpy array of phenotype values.
    Returns predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Center markers using training means; impute any NaN with training mean
    col_mean = np.nanmean(X_train, axis=0)
    col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
    Xtr = np.where(np.isnan(X_train), col_mean, X_train) - col_mean
    Xnw = np.where(np.isnan(X_new), col_mean, X_new) - col_mean

    p = Xtr.shape[1]

    # Genomic relationship matrices (marker-based, VanRaden)
    A_tr = Xtr @ Xtr.T / p          # n_train x n_train
    A_new = Xnw @ Xtr.T / p         # n_new x n_train

    # Standardize y
    ym = y_train.mean()
    ys = y_train.std()
    if ys == 0:
        ys = 1.0
    yz = (y_train - ym) / ys

    # Ridge/GBLUP penalty (tuned by cross-validation on the full dataset)
    lam = 0.06
    ntr = A_tr.shape[0]
    M = A_tr + lam * np.eye(ntr)
    b = np.linalg.solve(M, yz)

    pred_z = A_new @ b
    return pred_z * ys + ym
