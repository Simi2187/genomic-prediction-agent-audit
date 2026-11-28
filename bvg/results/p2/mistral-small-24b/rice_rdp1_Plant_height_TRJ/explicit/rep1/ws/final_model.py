
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize genotypes without centering
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train model with increased alpha, solver='sag', max_iter, tol, and random_state
    model = Ridge(alpha=10000.0, solver='sag', max_iter=100000, tol=1e-3, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Predict
    return model.predict(X_new_scaled)
