
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA

def fit_predict(X_train, y_train, X_new):
    # Use RobustScaler to handle outliers and zero-variance columns
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Perform PCA to reduce dimensionality
    pca = PCA(n_components=0.95)  # Retain 95% of the variance
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_new_pca = pca.transform(X_new_scaled)

    # Initialize and fit the Kernel Ridge Regression model with the best parameters
    model = KernelRidge(kernel='rbf', alpha=1, gamma=1)  # Replace with the best parameters found
    model.fit(X_train_pca, y_train)

    # Predict on the new data
    predictions = model.predict(X_new_pca)
    return predictions
