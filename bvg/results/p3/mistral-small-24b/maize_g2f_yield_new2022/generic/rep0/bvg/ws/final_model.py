import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotype data
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train a Ridge Regression model with the evaluated parameters
    model = Ridge(alpha=1.0, solver='cholesky', max_iter=1000, tol=1e-3)
    model.fit(X_train_scaled, y_train)

    # Make predictions on the new data
    return model.predict(X_new_scaled)
