
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def fit_predict(X_train, y_train, X_new):
    # Reduce dimensionality with PCA
    pca = PCA(n_components=0.95)
    X_train_pca = pca.fit_transform(X_train)
    X_new_pca = pca.transform(X_new)

    # Standardize the reduced genotypes
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train_pca)
    X_new_scaled = scaler.transform(X_new_pca)

    # Train model with alpha=1.0 (recommended for genomic prediction)
    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train)

    # Predict
    return model.predict(X_new_scaled)
