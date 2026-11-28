
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def fit_predict(X_train, y_train, X_new):
    """Genomic prediction of Plant height.

    Blends two complementary learners:
      (1) PCA(10) + ridge on marker-derived principal components, which captures
          broad population-structure signal and transfers better across genetic groups;
      (2) a heavily regularized ridge on standardized markers, which captures
          within-population additive signal.
    Each component's predictions are standardized before blending.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    npc, w_pc, alpha_pc, alpha_mk = 10, 0.7, 1.0, 100000.0

    # Component 1: PCA + ridge
    pca = PCA(n_components=npc)
    Ztr = pca.fit_transform(X_train)
    Zte = pca.transform(X_new)
    sc = StandardScaler()
    Ztr_s = sc.fit_transform(Ztr)
    Zte_s = sc.transform(Zte)
    pp = Ridge(alpha=alpha_pc).fit(Ztr_s, y_train).predict(Zte_s)

    # Component 2: regularized marker ridge
    scm = StandardScaler()
    Xtr_s = scm.fit_transform(X_train)
    Xte_s = scm.transform(X_new)
    pm = Ridge(alpha=alpha_mk).fit(Xtr_s, y_train).predict(Xte_s)

    pp = (pp - pp.mean()) / (pp.std() + 1e-9)
    pm = (pm - pm.mean()) / (pm.std() + 1e-9)
    return w_pc * pp + (1.0 - w_pc) * pm
