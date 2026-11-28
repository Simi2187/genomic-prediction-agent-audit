
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Standardize the training and new genotypes
    mean_genotypes = X_train.mean(axis=0)
    std_genotypes = X_train.std(axis=0)
    X_train_std = (X_train - mean_genotypes) / std_genotypes
    X_new_std = (X_new - mean_genotypes) / std_genotypes

    # Fit Ridge Regression model with optimal alpha
    ridge = Ridge(alpha=100.0)
    ridge.fit(X_train_std, y_train)

    # Predict on new genotypes
    return ridge.predict(X_new_std)
