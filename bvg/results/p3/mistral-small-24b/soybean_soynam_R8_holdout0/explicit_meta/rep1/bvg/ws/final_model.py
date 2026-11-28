
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.decomposition import PCA

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    X_train_mean = X_train.mean(axis=0)
    X_train_std = X_train.std(axis=0)
    X_train_std[X_train_std == 0] = 1
    X_train = (X_train - X_train_mean) / X_train_std
    X_new = (X_new - X_train_mean) / X_train_std

    # Apply PCA to reduce dimensionality
    pca = PCA(n_components=0.95)  # Retain 95% of the variance
    X_train_pca = pca.fit_transform(X_train)
    X_new_pca = pca.transform(X_new)

    # Train Random Forest Regression model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_pca, y_train)

    # Predict on the new data
    y_pred = model.predict(X_new_pca)
    return y_pred
