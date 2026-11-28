
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    pca = PCA(n_components=2)
    X_train_pca = pca.fit_transform(X_train)
    X_new_pca = pca.transform(X_new)
    model = Ridge(alpha=0.1)
    model.fit(X_train_pca, y_train)
    return model.predict(X_new_pca)
