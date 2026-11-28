
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction: PCA fixed effects + GBLUP (GRM) random effects.

    Designed for transfer to an unseen subpopulation. PCA on standardized markers
    captures population-level structure as fixed effects; the GBLUP term uses a
    genomic relationship matrix built from the raw marker matrix with strong
    shrinkage, modelling additive genetic covariance robustly across populations.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)

    ncomp = 20
    lam = 0.01
    p = X_train.shape[1]

    # PCA fixed effects on standardized markers
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(X_train)
    Xte_s = sc.transform(X_new)

    ncomp = int(min(ncomp, Xtr_s.shape[0] - 1, Xtr_s.shape[1]))
    pca = PCA(n_components=ncomp)
    Ztr = pca.fit_transform(Xtr_s)
    Zte = pca.transform(Xte_s)

    ridge = Ridge(alpha=1.0)
    ridge.fit(Ztr, y)
    base_tr = ridge.predict(Ztr)
    base_te = ridge.predict(Zte)

    # GBLUP on residuals using GRM built from RAW markers
    resid = y - base_tr
    K = X_train @ X_train.T / p
    K = K + np.eye(K.shape[0]) * lam
    alpha = np.linalg.solve(K, resid)
    Kte = X_new @ X_train.T / p
    gblup_te = Kte @ alpha

    return base_te + gblup_te
