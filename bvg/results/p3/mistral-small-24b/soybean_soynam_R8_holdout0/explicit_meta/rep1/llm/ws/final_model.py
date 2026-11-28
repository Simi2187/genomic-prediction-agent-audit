
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_new = scaler.transform(X_new)

    # Train Ridge Regression model
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)

    # Predict on the new data
    y_pred = model.predict(X_new)
    return y_pred
