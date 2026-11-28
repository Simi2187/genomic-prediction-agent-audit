
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_new_std = scaler.transform(X_new)

    # Fit Ridge Regression model with fixed alpha
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_std, y_train)

    # Predict on new genotypes
    return ridge.predict(X_new_std)
