
import numpy as np

def calculate_grm(X):
    return X @ X.T / X.shape[1]

def gblup(GRM, y, alpha=1.0):
    n = GRM.shape[0]
    h = np.linalg.inv(GRM + alpha * np.eye(n)) @ y
    return h

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    X_train = (X_train - mean) / std
    X_new = (X_new - mean) / std

    # Center the phenotypes
    y_train_centered = y_train - y_train.mean()

    # Calculate the genomic relationship matrix (GRM)
    GRM = calculate_grm(X_train)

    # Perform GBLUP with regularization
    u = gblup(GRM, y_train_centered)

    # Calculate the cross-GRM between training and new data
    cross_GRM = (X_train - mean) @ (X_new - mean).T / X_train.shape[1]

    # Predict on the new data
    return cross_GRM.T @ u + y_train.mean()
