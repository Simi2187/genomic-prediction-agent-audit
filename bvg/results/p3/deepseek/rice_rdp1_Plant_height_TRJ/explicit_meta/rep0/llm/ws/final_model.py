
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    npc = 10
    w_pc = 0.7
    alpha_pc = 1.0
    alpha_mk = 100000.0

    # Component 1: PCA on markers -> ridge (captures population structure / shared signal)
    pca = PCA(n_components=npc)
    Ztr = pca.fit_transform(X_train)
    Zte = pca.transform(X_new)
    sc = StandardScaler()
    Ztr_s = sc.fit_transform(Ztr)
    Zte_s = sc.transform(Zte)
    pp = Ridge(alpha=alpha_pc).fit(Ztr_s, y_train).predict(Zte_s)

    # Component 2: strongly regularized ridge on standardized markers
    scm = StandardScaler()
    Xtr_s = scm.fit_transform(X_train)
    Xte_s = scm.transform(X_new)
    pm = Ridge(alpha=alpha_mk).fit(Xtr_s, y_train).predict(Xte_s)

    # Standardize each component's predictions and blend
    pp = (pp - pp.mean()) / (pp.std() + 1e-9)
    pm = (pm - pm.mean()) / (pm.std() + 1e-9)
    pred = w_pc * pp + (1.0 - w_pc) * pm
    return pred
