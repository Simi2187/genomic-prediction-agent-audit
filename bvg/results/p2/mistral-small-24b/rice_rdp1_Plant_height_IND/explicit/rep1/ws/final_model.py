
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the training and new data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Initialize and fit the Kernel Ridge Regression model with RBF kernel
    model = KernelRidge(alpha=1.0, kernel='rbf', gamma=0.1)
    model.fit(X_train_scaled, y_train)

    # Make predictions on the new data
    predictions = model.predict(X_new_scaled)
    return predictions
