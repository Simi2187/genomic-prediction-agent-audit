import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Train Ridge regression model with fixed alpha
    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train)

    # Standardize the new data and make predictions
    X_new_scaled = scaler.transform(X_new)
    return model.predict(X_new_scaled)
