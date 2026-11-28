import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the training and new data
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train the Ridge model with the best alpha found during cross-validation
    model = Ridge(alpha=1000.000000)
    model.fit(X_train_scaled, y_train)

    # Predict on the new data
    return model.predict(X_new_scaled)
