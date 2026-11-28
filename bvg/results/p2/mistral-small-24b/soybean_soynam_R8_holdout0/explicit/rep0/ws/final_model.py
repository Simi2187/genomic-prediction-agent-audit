
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize genotypes
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train ridge regression model
    model = Ridge(alpha=1000)
    model.fit(X_train_scaled, y_train)

    # Predict on new data
    return model.predict(X_new_scaled)
