
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotype data with centering
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Fit Ridge Regression model with optimized alpha
    model = Ridge(alpha=100.0)  # Most common optimal alpha from cross-validation
    model.fit(X_train_scaled, y_train)

    # Predict
    y_pred = model.predict(X_new_scaled)
    return y_pred
