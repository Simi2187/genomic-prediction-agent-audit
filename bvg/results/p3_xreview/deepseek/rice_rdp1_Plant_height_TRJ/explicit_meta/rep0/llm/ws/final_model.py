import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Project onto leading principal components (captures population structure
    # and shared genetic signal that transfers across groups), then ridge.
    npc = 10
    pca = PCA(n_components=npc)
    Ztr = pca.fit_transform(X_train)
    Zte = pca.transform(X_new)

    sc = StandardScaler()
    Ztr_s = sc.fit_transform(Ztr)
    Zte_s = sc.transform(Zte)

    model = Ridge(alpha=1.0)
    model.fit(Ztr_s, y_train)
    return model.predict(Zte_s)
