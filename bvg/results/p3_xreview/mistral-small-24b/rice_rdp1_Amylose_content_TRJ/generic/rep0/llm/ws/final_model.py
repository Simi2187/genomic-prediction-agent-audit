
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Initialize and fit the ridge regression model with fixed alpha
    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train)

    # Make predictions
    return model.predict(X_new_scaled)
