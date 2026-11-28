
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Initialize scaler
    scaler = StandardScaler()

    # Center and scale the genotypes
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Fit Ridge Regression model with tuned alpha
    model = Ridge(alpha=10.0)
    model.fit(X_train_scaled, y_train)

    return model.predict(X_new_scaled)
