import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train Kernel Ridge Regression with RBF kernel
    model = KernelRidge(alpha=1.0, kernel='rbf', gamma=10)
    model.fit(X_train_scaled, y_train)

    # Make predictions
    return model.predict(X_new_scaled)
