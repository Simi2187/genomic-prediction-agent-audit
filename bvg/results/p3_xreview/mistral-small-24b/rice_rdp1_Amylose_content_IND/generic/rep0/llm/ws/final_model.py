
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes using only the training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Fit a Ridge Regression model
    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train)

    # Make predictions on the new data
    return model.predict(X_new_scaled)
