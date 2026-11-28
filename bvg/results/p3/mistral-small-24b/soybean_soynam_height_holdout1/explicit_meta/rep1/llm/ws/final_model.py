
import numpy as np

def calculate_grm(X):
    return X @ X.T / X.shape[1]

def gblup(GRM, y, alpha=1e-6):
    # Center the phenotypes
    y_centered = y - np.mean(y)

    # Center and regularize the GRM
    GRM_centered = GRM - np.mean(GRM)
    GRM_centered = GRM_centered + alpha * np.eye(GRM.shape[0])

    # Solve for genomic values
    u = np.linalg.inv(GRM_centered) @ y_centered
    return u + np.mean(y)

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    X_train_centered = (X_train - mean) / std
    X_new_centered = (X_new - mean) / std

    # Calculate the genomic relationship matrix (GRM)
    GRM = calculate_grm(X_train_centered)

    # Perform GBLUP
    u = gblup(GRM, y_train)

    # Calculate the cross-GRM between training and new data
    cross_GRM = X_train_centered @ X_new_centered.T / X_train_centered.shape[1]

    # Predict on the new data
    return cross_GRM.T @ u
