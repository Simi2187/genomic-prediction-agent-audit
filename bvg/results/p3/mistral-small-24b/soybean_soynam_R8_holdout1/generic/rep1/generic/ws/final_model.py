import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes (all columns except the last one)
    mean_genotypes = X_train[:, :-1].mean(axis=0)
    std_genotypes = X_train[:, :-1].std(axis=0)
    X_train_std = (X_train[:, :-1] - mean_genotypes) / std_genotypes
    X_new_std = (X_new[:, :-1] - mean_genotypes) / std_genotypes

    # One-hot encode the family information
    encoder = OneHotEncoder(sparse_output=False)
    X_train_family = encoder.fit_transform(X_train[:, -1].astype(int).reshape(-1, 1))
    X_new_family = encoder.transform(X_new[:, -1].astype(int).reshape(-1, 1))

    # Combine standardized genotypes and one-hot encoded family information
    X_train_combined = np.hstack((X_train_std, X_train_family))
    X_new_combined = np.hstack((X_new_std, X_new_family))

    # Fit Ridge Regression model
    ridge = Ridge(alpha=0.1)
    ridge.fit(X_train_combined, y_train)

    # Predict on new genotypes
    return ridge.predict(X_new_combined)
