import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Train model
    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train)

    # Standardize the new data
    X_new_scaled = scaler.transform(X_new)

    # Predict
    return model.predict(X_new_scaled)
