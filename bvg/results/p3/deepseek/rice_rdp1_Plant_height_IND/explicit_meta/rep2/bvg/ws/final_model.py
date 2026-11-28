
import numpy as np
from sklearn.decomposition import PCA

def fit_predict(X_train, y_train, X_new):
    """Genomic prediction for a genetic group not represented in training.

    Strategy: standardize markers, reduce to a low-rank representation via PCA
    (captures shared population structure / additive genetic signal that
    transfers across subpopulations), then fit ridge regression (dual form)
    in the PC space. This avoids overfitting to subpopulation-specific SNP
    effects that a full-SNP model would learn, which is essential when the
    test group is genetically distinct from the training set.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)

    # Standardize markers using training statistics
    mu = X_train.mean(axis=0, keepdims=True)
    sd = X_train.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    # Low-rank representation (shared structure)
    n_comp = min(50, Xtr.shape[0] - 1, Xtr.shape[1])
    pca = PCA(n_components=n_comp, random_state=0)
    Ztr = pca.fit_transform(Xtr)
    Zte = pca.transform(Xte)

    # Ridge regression in PC space (dual form, safe for any n/p)
    ym = y_train.mean()
    yc = y_train - ym
    lam = 10.0
    n = Ztr.shape[0]
    K = Ztr @ Ztr.T
    alpha = np.linalg.solve(K + lam * np.eye(n), yc)
    pred = Zte @ (Ztr.T @ alpha) + ym
    return np.asarray(pred).ravel()
