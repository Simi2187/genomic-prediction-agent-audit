
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes without centering or scaling
    # This preserves the genetic structure more effectively
    scaler = StandardScaler(with_mean=False, with_std=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Initialize and fit Ridge Regression model
    ridge = Ridge(alpha=1.0, solver='lsqr', max_iter=10000)
    ridge.fit(X_train_scaled, y_train)

    # Make predictions
    return ridge.predict(X_new_scaled)
