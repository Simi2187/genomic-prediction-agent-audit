
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes using training set statistics
    scaler = StandardScaler(with_mean=False)  # Center=False to preserve sparsity
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Initialize and train the Ridge Regression model
    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train)

    # Make predictions on the new data
    y_pred = model.predict(X_new_scaled)
    return y_pred
