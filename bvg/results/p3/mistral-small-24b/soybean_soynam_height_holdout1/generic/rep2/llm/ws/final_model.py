
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.linalg import svd

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes globally
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Perform SVD with truncation
    U, s, Vt = svd(X_train_scaled, full_matrices=False)

    # Truncate SVD components to keep only those with singular values > 1
    threshold = 1
    mask = s > threshold
    Vt = Vt[mask, :]

    # Transform data using truncated SVD
    X_train_svd = X_train_scaled @ Vt.T
    X_new_svd = X_new_scaled @ Vt.T

    # Fit Ridge regression
    model = Ridge(alpha=1.0)
    model.fit(X_train_svd, y_train)

    # Make predictions
    return model.predict(X_new_svd)
