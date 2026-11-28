
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Center the yield values
    mean_yield = y_train.mean()
    y_train_centered = y_train - mean_yield

    # Standardize the genotypes and handle zero-variance markers
    mean_train = X_train.mean(axis=0)
    std_train = X_train.std(axis=0)
    std_train[std_train == 0] = 1.0  # Avoid division by zero
    X_train_std = (X_train - mean_train) / std_train
    X_new_std = (X_new - mean_train) / std_train

    # Fit the Ridge Regression model
    model = Ridge(alpha=100)
    model.fit(X_train_std, y_train_centered)

    # Make predictions
    y_pred = model.predict(X_new_std)

    return y_pred
