
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_ridge import KernelRidge

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train the model
    model = KernelRidge(alpha=1.0, gamma=1.0)
    model.fit(X_train_scaled, y_train)

    # Predict
    return model.predict(X_new_scaled)
