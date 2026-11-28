
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    X_train_mean = X_train.mean(axis=0)
    X_train_std = X_train.std(axis=0)
    X_train = (X_train - X_train_mean) / X_train_std
    X_new = (X_new - X_train_mean) / X_train_std

    # Compute the genomic relationship matrix for the training set
    G = (X_train @ X_train.T) / X_train.shape[1]

    # Add a small identity matrix to ensure numerical stability
    G = G + np.eye(G.shape[0]) * 1e-6

    # Train the model
    model = Ridge(alpha=1.0)
    model.fit(G, y_train)

    # Compute the genomic relationship matrix between the training and test sets
    G_cross = (X_new @ X_train.T) / X_new.shape[1]

    # Make predictions
    predictions = model.predict(G_cross)
    return predictions
