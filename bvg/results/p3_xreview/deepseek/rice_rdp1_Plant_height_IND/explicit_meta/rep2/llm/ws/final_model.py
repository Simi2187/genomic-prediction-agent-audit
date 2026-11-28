
import numpy as np
from sklearn.decomposition import PCA


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction intended for a genetic group not represented in training.

    A full-SNP model overfits to subpopulation-specific marker effects and transfers
    poorly across divergent groups, so we first standardize markers and reduce them
    to a low-rank representation (PCA), then fit ridge regression in that space.
    This captures shared additive / population-structure signal that is more likely
    to transfer to a new subpopulation. The configuration (50 components, ridge
    penalty 10) is fixed a priori and not tuned on the evaluation folds.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)

    mu = X_train.mean(axis=0, keepdims=True)
    sd = X_train.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    n_comp = min(50, Xtr.shape[0] - 1, Xtr.shape[1])
    pca = PCA(n_components=n_comp, random_state=0)
    Ztr = pca.fit_transform(Xtr)
    Zte = pca.transform(Xte)

    ym = y_train.mean()
    yc = y_train - ym
    lam = 10.0
    n = Ztr.shape[0]
    K = Ztr @ Ztr.T
    alpha = np.linalg.solve(K + lam * np.eye(n), yc)
    pred = Zte @ (Ztr.T @ alpha) + ym
    return np.asarray(pred).ravel()
