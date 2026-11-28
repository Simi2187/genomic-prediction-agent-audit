
import numpy as np
from sklearn.preprocessing import StandardScaler


def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction via a genomic relationship matrix (GRM).

    SNPs are standardized, a GRM is built on the training set, and the test
    set is predicted with the GBLUP mixed-model solution. This shrinks
    predictions toward the training mean and relies on additive genetic
    relationships rather than raw marker effects, which is more robust when
    transferring to an unseen genetic group.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    sc = StandardScaler()
    Xtr = sc.fit_transform(X_train)
    Xte = sc.transform(X_new)

    p = Xtr.shape[1]
    G = Xtr @ Xtr.T / p          # n x n training GRM
    Gte = Xte @ Xtr.T / p        # test x train relationships

    lam = 1.0
    A = G + lam * np.eye(G.shape[0])
    mu = y_train.mean()
    alpha = np.linalg.solve(A, y_train - mu)
    return Gte @ alpha + mu
