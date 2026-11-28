
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def fit_predict(X_train, y_train, X_new):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_new = scaler.transform(X_new)

    pca = PCA(n_components=20)
    X_train = pca.fit_transform(X_train)
    X_new = pca.transform(X_new)

    model = Ridge(alpha=0.001)
    model.fit(X_train, y_train)
    return model.predict(X_new)
