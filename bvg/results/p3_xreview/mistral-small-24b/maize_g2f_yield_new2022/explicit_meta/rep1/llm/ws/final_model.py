
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes and phenotypes
    genotype_scaler = StandardScaler()
    X_train_scaled = genotype_scaler.fit_transform(X_train)
    X_new_scaled = genotype_scaler.transform(X_new)

    phenotype_scaler = StandardScaler()
    y_train_scaled = phenotype_scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_new_scaled = phenotype_scaler.transform(y_new.reshape(-1, 1)).flatten()

    # Remove near-zero variance features
    selector = VarianceThreshold(threshold=1e-6)
    X_train_reduced = selector.fit_transform(X_train_scaled)
    X_new_reduced = selector.transform(X_new_scaled)

    # Apply PCA
    pca = PCA(n_components=0.95)
    X_train_pca = pca.fit_transform(X_train_reduced)
    X_new_pca = pca.transform(X_new_reduced)

    # Train a Ridge Regression model with tuned alpha
    model = Ridge(alpha=100.0)
    model.fit(X_train_pca, y_train_scaled)

    # Predict on the new data and inverse transform
    y_pred_scaled = model.predict(X_new_pca)
    y_pred = phenotype_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    return y_pred
