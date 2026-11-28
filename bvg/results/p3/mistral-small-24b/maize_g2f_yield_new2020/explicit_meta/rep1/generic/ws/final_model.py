
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA

def fit_predict(X_train, y_train, X_new):
    # Perform PCA to reduce dimensionality with a fixed number of components
    n_components = 400
    pca = PCA(n_components=n_components, random_state=42)
    X_train_pca = pca.fit_transform(X_train)
    X_new_pca = pca.transform(X_new)

    model = Ridge(alpha=0.5)
    model.fit(X_train_pca, y_train)
    return model.predict(X_new_pca)
