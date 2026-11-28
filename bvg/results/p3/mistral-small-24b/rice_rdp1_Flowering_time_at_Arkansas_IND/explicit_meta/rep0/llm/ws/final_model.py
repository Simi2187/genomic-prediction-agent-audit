
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes and phenotypes
    genotype_scaler = StandardScaler()
    phenotype_scaler = StandardScaler()

    X_train_scaled = genotype_scaler.fit_transform(X_train)
    y_train_scaled = phenotype_scaler.fit_transform(y_train.reshape(-1, 1))

    # Train a ridge regression model
    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train_scaled.ravel())

    # Standardize the new data
    X_new_scaled = genotype_scaler.transform(X_new)

    # Predict on the new data
    y_pred_scaled = model.predict(X_new_scaled)

    # Inverse transform the predictions
    y_pred = phenotype_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1))

    return y_pred
