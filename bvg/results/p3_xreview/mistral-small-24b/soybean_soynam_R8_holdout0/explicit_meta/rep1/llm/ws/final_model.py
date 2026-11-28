
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_new = scaler.transform(X_new)

    # Apply PCA to reduce dimensionality
    pca = PCA(n_components=0.95)  # Retain 95% of the variance
    X_train_pca = pca.fit_transform(X_train)
    X_new_pca = pca.transform(X_new)

    # Train Ridge Regression model
    model = Ridge(alpha=1.0)
    model.fit(X_train_pca, y_train)

    # Predict on the new data
    y_pred = model.predict(X_new_pca)
    return y_pred
