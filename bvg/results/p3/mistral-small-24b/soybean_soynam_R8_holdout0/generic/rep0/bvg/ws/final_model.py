
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotype data
    scaler = StandardScaler(with_mean=False)  # Avoid mean centering for genomic data
    X_train_std = scaler.fit_transform(X_train)

    # Train a Ridge Regression model with optimized alpha parameter
    model = Ridge(alpha=0.1)
    model.fit(X_train_std, y_train)

    # Standardize the new genotype data
    X_new_std = scaler.transform(X_new)

    # Make predictions
    y_pred = model.predict(X_new_std)
    return y_pred
