import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_ridge import KernelRidge


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction for a novel (unseen, genetically distant) rice group.

    Ensemble of GBLUP (genomic relationship matrix, VanRaden-style) and ridge
    regression on standardized SNPs, combined on a standardized scale. Both
    components use FIXED, strongly regularized penalties chosen a priori (not
    tuned on held-out groups), to avoid overfitting the training correlation
    and to favour cross-population generalization.
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float).ravel()
    X_new = np.asarray(X_new, dtype=float)
    ym = float(y_train.mean())

    # ---- GBLUP via genomic relationship matrix ----
    Xall = np.vstack([X_train, X_new])
    Xc = Xall - Xall.mean(axis=0)
    G = Xc @ Xc.T / max(Xc.shape[1], 1)
    ntr = X_train.shape[0]
    Gtr = G[:ntr, :ntr]
    Gte = G[ntr:, :ntr]
    mg = KernelRidge(kernel="precomputed", alpha=1.0)
    mg.fit(Gtr, y_train - ym)
    pg = mg.predict(Gte) + ym

    # ---- Ridge on standardized genotypes ----
    sc = StandardScaler().fit(X_train)
    mr = Ridge(alpha=10000.0).fit(sc.transform(X_train), y_train)
    pr = mr.predict(sc.transform(X_new))

    # ---- Combine on standardized scale, map back to phenotype units ----
    pgz = (pg - pg.mean()) / (pg.std() + 1e-9)
    prz = (pr - pr.mean()) / (pr.std() + 1e-9)
    combined_z = 0.5 * pgz + 0.5 * prz
    scale = max(float(np.std(y_train)), 1e-6)
    out = combined_z * scale + ym
    return np.asarray(out, dtype=float)
